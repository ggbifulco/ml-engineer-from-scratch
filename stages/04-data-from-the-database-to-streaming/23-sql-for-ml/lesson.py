"""SQL for machine learning

A company's data live in a database, not in a CSV file. You learn to join tables without inflating the numbers, to use window functions and to build a training table that does not cheat about time.
https://futureintelligence.space/academy/paths/ml-engineer/sql-for-ml
"""
import sqlite3
import numpy as np, pandas as pd

def make_shop(n=3000, seed=0):                              # an online shop, one year of life
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=365)
    city = rng.choice(["Milano", "Roma", "Napoli", None], n, p=[.4, .3, .2, .1])
    joined, rate, quits = rng.integers(0, 270, n), rng.gamma(2, .012, n), rng.exponential(260, n)
    orders, tickets = [], []
    for c in range(n):
        last = min(joined[c] + quits[c], 365)                # after this day the customer is gone
        for day in np.flatnonzero(rng.random(365) < rate[c]):
            if joined[c] <= day < last:
                orders.append((c + 1, days[day].strftime("%Y-%m-%d"), round(rng.gamma(4, 12), 2)))
        for day in np.flatnonzero(rng.random(365) < .004):
            if joined[c] <= day < last:
                tickets.append((c + 1, days[day].strftime("%Y-%m-%d")))
    customers = [(c + 1, city[c], days[joined[c]].strftime("%Y-%m-%d")) for c in range(n)]
    return customers, orders, tickets

customers, orders, tickets = make_shop()
db = sqlite3.connect(":memory:")                            # a whole database, in memory
db.executescript("""
CREATE TABLE customers (id INTEGER PRIMARY KEY, city TEXT, joined TEXT);
CREATE TABLE orders    (id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT, amount REAL);
CREATE TABLE tickets   (id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT);
""")
db.executemany("INSERT INTO customers VALUES (?, ?, ?)", customers)
db.executemany("INSERT INTO orders (customer_id, day, amount) VALUES (?, ?, ?)", orders)
db.executemany("INSERT INTO tickets (customer_id, day) VALUES (?, ?)", tickets)

def ask(query, *values):                                    # runs a query, gives back a table
    return pd.read_sql_query(query, db, params=values)

print(ask("SELECT * FROM customers LIMIT 3").to_string(index=False))
print(ask("SELECT * FROM orders ORDER BY day LIMIT 3").to_string(index=False))

print(ask("""
SELECT c.city, COUNT(*) AS orders, ROUND(AVG(o.amount), 2) AS average
FROM orders AS o
JOIN customers AS c ON c.id = o.customer_id
WHERE o.day >= '2025-06-01'
GROUP BY c.city
HAVING COUNT(*) > 500
ORDER BY orders DESC
""").to_string(index=False))

inner = ask("SELECT c.id FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id")
left = ask("""
SELECT c.id, COUNT(o.id) AS n_orders
FROM customers c LEFT JOIN orders o ON o.customer_id = c.id
GROUP BY c.id
""")
print("customers:", len(customers))
print("after JOIN:     ", len(inner))
print("after LEFT JOIN:", len(left), "of which with 0 orders:", (left["n_orders"] == 0).sum())

true = ask("SELECT SUM(amount) AS s FROM orders")["s"][0]
wrong = ask("""
SELECT SUM(o.amount) AS s
FROM orders o JOIN tickets t ON t.customer_id = o.customer_id
""")["s"][0]
right = ask("""
WITH spent AS (SELECT customer_id, SUM(amount) AS total FROM orders GROUP BY customer_id),
     asked AS (SELECT customer_id, COUNT(*) AS n FROM tickets GROUP BY customer_id)
SELECT SUM(spent.total) AS s, COUNT(*) AS n
FROM spent LEFT JOIN asked ON asked.customer_id = spent.customer_id
""")
with_ticket = ask("""
SELECT SUM(amount) AS s FROM orders
WHERE customer_id IN (SELECT customer_id FROM tickets)
""")["s"][0]
print(f"spent by everybody:                {true:,.0f}")
print(f"spent by those who wrote to us:    {with_ticket:,.0f}")
print(f"the same, joining the two tables:  {wrong:,.0f}   (x {wrong / with_ticket:.2f})")
print(f"one row per customer, then join:   {right['s'][0]:,.0f}")

def count(condition):
    return ask(f"SELECT COUNT(*) AS n FROM customers WHERE {condition}")["n"][0]

print("all customers:           ", count("1 = 1"))
print("city = 'Milano':         ", count("city = 'Milano'"))
print("city <> 'Milano':        ", count("city <> 'Milano'"))
print("city IS NULL:            ", count("city IS NULL"))
print("city IS NOT 'Milano':    ", count("city IS NOT 'Milano'"))
print("not in ('Roma', NULL):   ", count("city NOT IN ('Roma', NULL)"))

print(ask("""
SELECT customer_id, day, amount,
       ROW_NUMBER() OVER w                        AS nth,
       ROUND(SUM(amount) OVER w, 2)               AS spent_so_far,
       julianday(day) - julianday(LAG(day) OVER w) AS days_since
FROM orders
WHERE customer_id = 6
WINDOW w AS (PARTITION BY customer_id ORDER BY day)
LIMIT 6
""").to_string(index=False))

TABLE = """
WITH past AS (SELECT * FROM orders WHERE day < :features_until),
spent AS (
    SELECT customer_id, COUNT(*) AS n_orders, AVG(amount) AS avg_amount,
           julianday(:cutoff) - julianday(MAX(day)) AS days_since_last
    FROM past GROUP BY customer_id),
asked AS (
    SELECT customer_id, COUNT(*) AS n_tickets
    FROM tickets WHERE day < :features_until GROUP BY customer_id),
future AS (
    SELECT DISTINCT customer_id FROM orders
    WHERE day >= :cutoff AND day < date(:cutoff, '+30 days'))
SELECT c.id, julianday(:cutoff) - julianday(c.joined) AS age,
       COALESCE(s.n_orders, 0) AS n_orders, s.avg_amount, s.days_since_last,
       COALESCE(a.n_tickets, 0) AS n_tickets,
       f.customer_id IS NOT NULL AS buys_again
FROM customers c
LEFT JOIN spent s ON s.customer_id = c.id
LEFT JOIN asked a ON a.customer_id = c.id
LEFT JOIN future f ON f.customer_id = c.id
WHERE c.joined < :cutoff
"""

def training_table(cutoff, features_until=None):
    values = {"cutoff": cutoff, "features_until": features_until or cutoff}
    return pd.read_sql_query(TABLE, db, params=values)

table = training_table("2025-09-01")
print(table.head(4).round(1).to_string(index=False))
print(len(table), "customers, who buys again:", f"{table['buys_again'].mean():.1%}")

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def exam(train, test):
    model = HistGradientBoostingClassifier(max_iter=60, max_depth=3, random_state=0)
    x = [c for c in train if c not in ("id", "buys_again")]
    model.fit(train[x], train["buys_again"])
    return roc_auc_score(test["buys_again"], model.predict_proba(test[x])[:, 1])

october = training_table("2025-10-01")                      # what the app will really see
peeking = training_table("2025-09-01", features_until="2026-01-01")
fake_exam = training_table("2025-10-01", features_until="2026-01-01")
print(f"careless table, careless exam: AUC {exam(peeking, fake_exam):.3f}")
print(f"careless table, real exam:     AUC {exam(peeking, october):.3f}")
print(f"right table, real exam:        AUC {exam(table, october):.3f}")

QUERY = "SELECT SUM(amount) FROM orders WHERE customer_id = ?"

def plan(query, *values):
    return db.execute("EXPLAIN QUERY PLAN " + query, values).fetchone()[-1]

print("before:", plan(QUERY, 6))
db.execute("CREATE INDEX orders_by_customer ON orders (customer_id, day)")
print("after: ", plan(QUERY, 6))
print("rows in the table:", len(orders), "  rows of customer 6:",
      ask("SELECT COUNT(*) AS n FROM orders WHERE customer_id = 6")["n"][0])

name = "x' OR 'a' = 'a"                                     # typed by someone in a search box
unsafe = ask(f"SELECT * FROM customers WHERE city = '{name}'")
safe = ask("SELECT * FROM customers WHERE city = ?", name)
print("customers shown, pasting the text:", len(unsafe), "  with a parameter:", len(safe))
