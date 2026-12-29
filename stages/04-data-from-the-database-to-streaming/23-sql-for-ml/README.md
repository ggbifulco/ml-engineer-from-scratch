[ML Engineer from scratch](../../../README.md) / [Data, from the database to streaming](../README.md)

# SQL for machine learning

A company's data live in a database, not in a CSV file. You learn to join tables without inflating the numbers, to use window functions and to build a training table that does not cheat about time.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/23-sql-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/sql-for-ml)

## Why you need it

In courses the data arrive in a file: you open it and they are already there, one row per example and one column per feature. On your first day at work there is no file. There is a **database** with 200 tables, and the one you need does not exist yet. You have to build it.

Take an online shop. You want to predict which customers will buy again within 30 days. The customers are in one table, the orders in another, the messages to support in a third. The model, instead, wants **one row per customer**, with everything in it.

The language for asking is called **SQL** (*Structured Query Language*). It is fifty years old, and almost every company keeps its data behind it. A request written in SQL is called a **query**.

Writing a query that works is easy. The trouble is that a wrong query works too: it returns a tidy table, with the wrong numbers. In this lesson you learn to:

- join several tables without losing customers and without counting the same money twice;
- handle missing values, which behave strangely in SQL;
- compute features such as "days since the previous order";
- build a training table in which the model does not see the future;
- understand why a query is slow.

## How it works

### Tables that talk to each other

A database is a set of **tables**. Each one is about a single thing: customers, orders, tickets. The rows are the cases, the columns the information.

![Two tables linked by the customer's identifier](figures/tables.en.svg)

*Customer 2 is written only once on the left. Their three orders mention them by id.*

Two terms you will hear all the time:

- the **primary key** identifies a row: no two customers have the same `id`;
- a **foreign key** is the id of a row that lives elsewhere: `customer_id` in `orders` says whose order it is.

Why not put everything in a single table? Because the city of a customer with 50 orders would be written 50 times. When they move house you would have to correct them all, and sooner or later you would forget one.

### A query is read in a different order

This query asks for the average spending per city:

> `SELECT` city, average amount `FROM` orders `WHERE` date from June `GROUP BY` city

You write it starting from `SELECT`, but the database runs it in another order:

![The order in which the database works](figures/order.en.svg)

*SELECT, which you write first, is almost the last to be run.*

Knowing this explains many errors. `WHERE` works before the groups exist, so it cannot contain a count: to discard small groups there is `HAVING`. And in many databases a name invented in `SELECT` does not exist yet when `WHERE` runs.

### Joining: who stays and who disappears

`JOIN` pairs the rows of two tables that have the same key. Whoever finds no match is **dropped**. `LEFT JOIN`, instead, keeps all the rows of the table on the left, and where the match is missing it writes `NULL`, that is, "empty".

![JOIN and LEFT JOIN compared](figures/joins.en.svg)

*Carla signed up and never bought anything. For a model she is a precious example.*

For machine learning the difference is huge. If the training table comes from a `JOIN` with the orders, customers who never bought are not in it. The model will never see them, and in production they will show up.

### Joining: when rows multiply

There is a second danger, less well known. If the same key appears several times in **both** tables, every row of one pairs with every row of the other:

$$
\text{rows} = \sum_{k} n_k \cdot m_k
$$

$k$ runs over the customers, $n_k$ is the number of orders of customer $k$ and $m_k$ the number of their tickets. The symbol $\sum_k$ says to add over all the customers.

![Three orders and two tickets become six rows](figures/fanout.en.svg)

*The customer spent 60 euros. After the join the sum says 120.*

It is called **fan-out**. It gives no errors and no warnings. The remedy: first summarise each table to **one row per customer**, then join. Every $m_k$ becomes 1 at most, and nothing multiplies.

### NULL means "I do not know"

`NULL` is not zero and it is not an empty text. It is an unknown value, and SQL takes that literally. "Is the unknown city different from Milan?" The honest answer is "I do not know". `WHERE` keeps only the rows where the answer is yes.

| Expression | Result |
|---|---|
| `NULL = NULL` | unknown |
| `NULL <> 'Milano'` | unknown |
| `city IS NULL` | true or false, always |
| `COUNT(*)` | counts all the rows |
| `COUNT(city)` | counts only the rows where `city` is not empty |
| `AVG(amount)` | ignores the empty ones, does not treat them as zero |

The last row has consequences for features. With three amounts, 10, 20 and a missing one:

$$
\text{AVG} = \frac{10 + 20}{2} = 15 \qquad \text{and not} \qquad \frac{10 + 20 + 0}{3} = 10
$$

If for you "missing" means "zero", you have to say so with `COALESCE(amount, 0)`, which returns the first non-empty value.

### Looking at the neighbouring rows

`GROUP BY` squeezes: many orders become one row. Sometimes, though, you want to keep every order and add some information that depends on the others: which order number it is, how much the customer had spent up to that moment, how many days since the previous one. That is the job of **window functions**.

![GROUP BY and a window function compared](figures/windows.en.svg)

*On the right the rows are still five. The green column is a running total, which restarts for each customer.*

You recognise them by `OVER (...)`. Inside there are two instructions: `PARTITION BY` says which rows are in the same group, `ORDER BY` in which order to look at them.

### The moment of the prediction

A training table for a problem about the future needs a date that separates two worlds. It is called the **cutoff**, and I write it $t_0$:

$$
\underbrace{x_i = f(\text{events with } t < t_0)}_{\text{features}} \qquad\qquad \underbrace{y_i = 1 \;\text{ if there is an order with } t_0 \le t < t_0 + 30}_{\text{answer}}
$$

In words: the features $x_i$ of customer $i$ use only events **before** the cutoff. The answer $y_i$ is 1 if there is at least one order in the following 30 days.

![The features before the cutoff, the answer after](figures/cutoff.en.svg)

*It is the same rule as in the lesson on leakage, written with two conditions on dates.*

### Why a query is slow

Without help, to find the orders of customer 6 the database reads **all** the rows. With 10 million orders, that is 10 million reads. An **index** is a sorted list, like the one at the back of a book. In a sorted list you search by halving each time:

$$
\text{comparisons} \approx \log_2 n
$$

$\log_2 n$ is how many times you can split $n$ in half before getting to 1. For a billion rows it is about 30.

![Rows to look at with and without an index](figures/index.en.svg)

*On the vertical axis each line is worth a thousand times the one below.*

An index is not free: it takes up space and must be updated at every write. You put it on the columns used for searching and joining, not on all of them.

## Build it

We use **SQLite**, a complete database already included in Python. The syntax is almost the same as in PostgreSQL, MySQL, BigQuery and Snowflake.

### Step 1: a shop inside a database

`make_shop` invents one year in the life of a shop: 3,000 customers who sign up on different days, buy at different rates and at some point vanish. `CREATE TABLE` creates an empty table, `INSERT` writes the rows into it.

```python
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
```
```text
 id   city     joined
  1   Roma 2025-08-28
  2 Milano 2025-02-14
  3 Milano 2025-05-25
  id  customer_id        day  amount
3836         1077 2025-01-02   30.28
4287         1221 2025-01-03   32.18
1012          312 2025-01-04   39.77
```

`SELECT *` means "all the columns", `LIMIT 3` "stop at three rows". From here on the function `ask` sends a query to the database and receives a pandas table.

The dates are texts in the year-month-day format. Written this way, alphabetical order is the same as calendar order, so `<` and `>=` work.

### Step 2: filtering and grouping

`AS` gives a shorter name, or a new one. `o` is the table of the orders, `c` that of the customers.

```python
print(ask("""
SELECT c.city, COUNT(*) AS orders, ROUND(AVG(o.amount), 2) AS average
FROM orders AS o
JOIN customers AS c ON c.id = o.customer_id
WHERE o.day >= '2025-06-01'
GROUP BY c.city
HAVING COUNT(*) > 500
ORDER BY orders DESC
""").to_string(index=False))
```
```text
  city  orders  average
Milano    3321    48.02
  Roma    2246    47.51
Napoli    1615    47.33
   NaN     728    47.64
```

Read it in the database's order: join orders and customers, keep only orders from June on, make one group per city, discard the groups with 500 orders or fewer, compute count and average, sort from the largest.

`NaN` is how pandas shows a `NULL`: 728 orders come from customers whose city we do not know. `GROUP BY` puts them all in a group of their own.

### Step 3: the missing customers

Let us count how many customers are left after the two kinds of join.

```python
inner = ask("SELECT c.id FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id")
left = ask("""
SELECT c.id, COUNT(o.id) AS n_orders
FROM customers c LEFT JOIN orders o ON o.customer_id = c.id
GROUP BY c.id
""")
print("customers:", len(customers))
print("after JOIN:     ", len(inner))
print("after LEFT JOIN:", len(left), "of which with 0 orders:", (left["n_orders"] == 0).sum())
```
```text
customers: 3000
after JOIN:      2323
after LEFT JOIN: 3000 of which with 0 orders: 677
```

With `JOIN` 677 customers out of 3,000 disappear, more than one in five. They are all customers who **never bought**, precisely those for whom the answer is most often "no". A model trained without them would be too optimistic.

Notice `COUNT(o.id)` and not `COUNT(*)`. A customer without orders still has a row, with everything empty: `COUNT(*)` would say 1, `COUNT(o.id)` rightly says 0.

### Step 4: money counted twice

How much did the customers who wrote to support spend? The most natural query joins orders and tickets. `WITH` gives a name to an intermediate result, so you can use it as if it were a table. It is called a **CTE** (*common table expression*).

```python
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
```
```text
spent by everybody:                505,757
spent by those who wrote to us:    268,624
the same, joining the two tables:  419,618   (x 1.56)
one row per customer, then join:   505,757
```

The right answer is 268,624. The direct join says 419,618, that is, 56% more. Whoever wrote to support three times has all their orders counted three times.

The last line shows the safe method: two summaries with one row per customer, then the join. The total goes back to the starting one, 505,757. **Always compare a total before and after every join**: it is the simplest check there is, and it finds almost all errors of this kind.

### Step 5: the traps of NULL

Six ways of counting customers. `IS` is like `=`, but it can handle empty values.

```python
def count(condition):
    return ask(f"SELECT COUNT(*) AS n FROM customers WHERE {condition}")["n"][0]

print("all customers:           ", count("1 = 1"))
print("city = 'Milano':         ", count("city = 'Milano'"))
print("city <> 'Milano':        ", count("city <> 'Milano'"))
print("city IS NULL:            ", count("city IS NULL"))
print("city IS NOT 'Milano':    ", count("city IS NOT 'Milano'"))
print("not in ('Roma', NULL):   ", count("city NOT IN ('Roma', NULL)"))
```
```text
all customers:            3000
city = 'Milano':          1219
city <> 'Milano':         1488
city IS NULL:             293
city IS NOT 'Milano':     1781
not in ('Roma', NULL):    0
```

"Milan" and "not Milan" together make 2,707, not 3,000. The 293 missing ones have an empty city.

The last line is the most insidious: a single `NULL` in the `NOT IN` list and the result is **zero rows**, always. "Is it different from Rome and different from an unknown?" Nobody can say. It often happens when the list comes from another query, and whoever reads it concludes that there are no customers.

### Step 6: every row looks at the previous ones

`LAG(day)` is the value of `day` in the row before. `julianday` turns a date into a number of days, so the difference can be computed. `WINDOW w AS` avoids repeating the same window three times.

```python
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
```
```text
 customer_id        day  amount  nth  spent_so_far  days_since
           6 2025-02-16   29.21    1         29.21         NaN
           6 2025-05-30   25.57    2         54.78       103.0
           6 2025-05-31   50.93    3        105.71         1.0
           6 2025-06-18   49.49    4        155.20        18.0
           6 2025-06-23   35.14    5        190.34         5.0
           6 2025-07-14   56.79    6        247.13        21.0
```

The first order has no previous one, so `days_since` is empty. From the second on you can see this customer's rhythm: a 103-day pause, then purchases closer and closer together. It is a feature that `GROUP BY` alone could not compute.

`ROW_NUMBER` has another very common use: with `ORDER BY day DESC` row number 1 is the most recent. Keeping only that one gives you "the last order of each customer", or removes duplicates.

### Step 7: the training table

Here is the whole query. It looks long, but it is made of pieces you know: four CTEs with one row per customer, then three `LEFT JOIN`s starting from the customers. `:cutoff` is a parameter, to which Python will give a value.

```python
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
```
```text
 id   age  n_orders  avg_amount  days_since_last  n_tickets  buys_again
  1   4.0         0         NaN              NaN          0           0
  2 199.0         0         NaN              NaN          0           0
  3  99.0         0         NaN              NaN          0           0
  4  29.0         0         NaN              NaN          1           1
2718 customers, who buys again: 29.2%
```

2,718 customers already signed up on 1 September, 29.2% of whom buy again. Three choices to notice:

- an empty `n_orders` becomes 0, because whoever is not there really has zero orders;
- an empty `avg_amount` stays empty, because the average spending of those who never bought **does not exist**. scikit-learn's gradient boosting handles empty values by itself;
- `buys_again` looks from `cutoff` on, all the other columns only before it.

The cutoff is a parameter, and this is a huge advantage: the same query builds the table for September, for October and for every month to come.

### Step 8: what happens if you peek

We train on September and hold the exam on October. `peeking` is the table of someone who forgot the condition on the dates: it also counts the orders after the cutoff. It is the most common mistake, because the query "count each customer's orders" looks harmless.

```python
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
```
```text
careless table, careless exam: AUC 0.968
careless table, real exam:     AUC 0.688
right table, real exam:        AUC 0.767
```

With the mistake in the exam as well, the AUC is 0.968: a triumph. In reality, where the future is unknown, the same model drops to 0.688. The model built with the right table looked more modest and is in fact the better of the two: 0.767.

If a model gives you a result that is too good, the first thing to reread is the query, not the algorithm.

### Step 9: an index and a parameter

`EXPLAIN QUERY PLAN` asks the database **how** it means to run a query, without running it. Then we try searching for the customers of a city typed by a stranger into a search box.

```python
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
```
```text
before: SCAN orders
after:  SEARCH orders USING INDEX orders_by_customer (customer_id=?)
rows in the table: 10559   rows of customer 6: 9
customers shown, pasting the text: 3000   with a parameter: 0
```

Before, `SCAN`: it reads all 10,559 rows. After, `SEARCH`: it goes straight to the 9 of customer 6. With so few data you would not notice the difference. With a hundred million rows it is seconds against thousandths.

The second part is about security. By pasting the text into the query, `x' OR 'a' = 'a` becomes a condition that is always true, and the stranger sees all 3,000 customers. It is **SQL injection**. With the question mark the text stays a text: no city has that name, zero results. **Never build a query by pasting values that come from outside.**

Run it: `python learn.py run 23`.

## In production

### Where a company's queries run

There are two families of databases, and it pays to know which one you are talking to.

| | Application database | Data warehouse |
|---|---|---|
| Examples | PostgreSQL, MySQL | BigQuery, Snowflake, Redshift, Databricks SQL |
| Made for | A few rows at a time, many times a second | Summarising billions of rows |
| How it stores data | By rows | By columns |
| What you pay for | The server being on | Often the data read by each query |

**Do not launch a heavy query on the application's database**: you would slow down the site while customers are buying. The data are copied to the warehouse, usually every night, and there you can work in peace. Where you pay for the data read, `SELECT *` on a huge table has a price: ask only for the columns you need.

### SQL or pandas?

| SQL is better for | pandas is better for |
|---|---|
| Filtering, joining, grouping a lot of data | Exploring a table that is already small |
| A result much smaller than the starting data | Charts, unusual calculations, NumPy |
| A table that other people need too | Trials you will throw away |

The rule: **take the computation to where the data are**, not the data to where the computation is. Downloading 50 million rows and then doing a `groupby` in pandas is slow, and often fills up the memory. If instead you have CSV or Parquet files on your computer, **DuckDB** runs SQL queries on them with no server.

### Queries are code

The training table must be treated like the rest of the project: `.sql` files in the repository, a review by a colleague, automatic checks. Many companies use **dbt**, a tool that organises queries into linked models. A check that is always worth it:

```sql
-- must return zero rows: one row per customer, or a join has gone wrong
SELECT id, COUNT(*) AS copies
FROM training_table
GROUP BY id
HAVING COUNT(*) > 1;

-- in PostgreSQL: how will this query run, and how long does it really take?
EXPLAIN ANALYZE
SELECT customer_id, SUM(amount) FROM orders WHERE day >= '2025-06-01' GROUP BY customer_id;
```

### More cutoffs, more examples

With a single cutoff you have one example per customer. You can build the table on 1 June, 1 July and 1 August, then stack them: three times the examples, and the model sees different seasons. Two cautions:

- the same customer appears several times, so the test must come **later** in time, as in the lesson on time series;
- leave at least 30 days, the length of the answer, between the last training cutoff and the test one. Otherwise the training answers contain days of the exam.

## Where it breaks

**Starting from the orders table.** Those who never bought are not there. Always start from the full list of whoever you want to predict, then add the rest with `LEFT JOIN`.

**Joining before summarising.** Two tables with several rows per customer multiply. First one row per customer, then the join. And compare a total before and after.

**A filter that cancels the LEFT JOIN.** `LEFT JOIN orders o ... WHERE o.amount > 0` removes those without orders, because for them `amount` is empty. The condition goes inside the `ON`, or in a CTE before the join.

**Forgetting about NULLs.** `<>` and `NOT IN` drop them silently. Before using a column, count how many empty values it has.

**Using today's date.** `date('now')` in a training query makes the features change at every run, and you can never repeat the same experiment. The cutoff is a parameter.

**Trusting a column that gets overwritten.** `customers.status = 'closed'` is true today, but on the day of the cutoff it was not yet. If the table keeps only the last value, that column tells the future.

## Key terms

| Term | What it means |
|---|---|
| SQL | The language for querying a database |
| Query | A request written in SQL |
| Primary key | The column that identifies a row |
| Foreign key | The id of a row that lives in another table |
| JOIN, LEFT JOIN | Joining two tables, dropping or keeping whoever has no match |
| Fan-out | Rows that multiply because the key repeats on both sides |
| NULL | An unknown value, different from zero |
| CTE | An intermediate result with a name, written with `WITH` |
| Window function | A calculation on neighbouring rows that does not squeeze them |
| Cutoff | The date that separates the features from the answer |
| Index | A sorted list that avoids reading the whole table |
| Data warehouse | A database made for summarising large amounts of data |

## Exercise: A training table with no cheating

Three tables: customers, orders, visits to the site. From these you must get the rows to train a model that predicts who will buy in the next few days. The Python code only launches the query: SQL does the work, on SQLite.

- **`training_rows`** creates one row for each customer who joined before `today`. The features look only at the past, the label only at the future. Those who have never bought must appear too. *Hint: sum up orders and visits separately, in two `WITH`s, and only then join them to the customers with `LEFT JOIN`. If you join first, every order is repeated for every visit and the spending swells.*
- **`largest_orders`** returns the `k` largest orders of each customer. *Hint: `ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)`. You cannot filter a window function in the same `SELECT`: put it in a subquery.*

The tests check the days at the edges: an order made exactly on `today` belongs to the future.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 23
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Ada has 3 orders and 2 tickets, Bruno 1 order and no tickets, Carla no orders and 4 tickets. How many rows does `orders JOIN tickets` on the customer id give? And `orders LEFT JOIN tickets`? *Hint: use the formula, then add whoever is left without a match on the left.*
2. **The first purchase.** Write a query that gives, for each customer, the day and the amount of the **first** order. *Hint: `ROW_NUMBER()` in a CTE, then `WHERE nth = 1`.*
3. **Two new features.** Add to the training table the spending in the last 30 days before the cutoff and the average number of days between one order and the next. Does October's AUC improve? *Hint: for the second one compute `LAG` in a CTE and the average in the following one.*
4. **Three cutoffs.** Build the training set with cutoffs on 1 June, 1 July and 1 August and hold the exam on 1 October. Compare the AUC with that of a single cutoff. *Hint: `pd.concat` of three calls to `training_table`.*

**Done when** your table has exactly one row per customer, the total of the amounts matches that of the orders table, and for each column you can point to the condition that stops it from seeing the future.

## Check your understanding

**1. You want one row for every customer, including those with no orders. What do you use?**

- **A.** `JOIN` between customers and orders
- **B.** `LEFT JOIN` starting from customers
- **C.** `WHERE` with a condition on the orders

<details>
<summary>Answer</summary>

**B.** LEFT JOIN keeps every row of the table on the left. In the lesson, JOIN makes 677 customers out of 3,000 disappear.

</details>

**2. A customer has 4 orders and 3 tickets. You join the two tables on the customer id: how many rows do you get for them?**

- **A.** 7
- **B.** 4
- **C.** 12

<details>
<summary>Answer</summary>

**C.** Every order pairs with every ticket: 4 × 3. If you then add up the amounts, you count them three times.

</details>

**3. The city column is sometimes empty (NULL). What does `WHERE city <> 'Milano'` return?**

- **A.** Those who live elsewhere, but not those with an empty city
- **B.** Everybody not from Milan, empty ones included
- **C.** An error

<details>
<summary>Answer</summary>

**A.** A comparison with NULL gives neither true nor false, but unknown. WHERE keeps only what is true.

</details>

**4. What is the difference between `GROUP BY` and a window function?**

- **A.** None, they are two ways of writing the same thing
- **B.** Window functions only work with dates
- **C.** GROUP BY leaves one row per group, the window function keeps all the rows and adds a column

<details>
<summary>Answer</summary>

**C.** That is why window functions let you compute running totals and compare each row with the previous one.

</details>

**5. You predict who will buy in September. Up to which day can you look at the orders to compute the features?**

- **A.** Up to 31 August
- **B.** Up to today, the more data the better
- **C.** Up to 30 September

<details>
<summary>Answer</summary>

**A.** On 1 September the model does not know the future. With peeking features, the exam says AUC 0.968 while reality says 0.688.

</details>

## Go deeper

- [PostgreSQL: Window Functions](https://www.postgresql.org/docs/current/tutorial-window.html)
- [SQLite: Query Planning](https://www.sqlite.org/queryplanner.html)
- [Use The Index, Luke!](https://use-the-index-luke.com/)

---

[← 22. Explaining a model: Shapley values, fairness and rules](../../03-evaluating-a-model-properly/22-explainability-fairness/README.md) &nbsp;·&nbsp; [24. Big data: Spark and Databricks →](../24-spark-databricks/README.md)
