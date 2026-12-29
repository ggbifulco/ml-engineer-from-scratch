"""A training table with no cheating: reference solution"""
"""The tables, in a sqlite3 connection:

customers(id, joined)            joined: the day they signed up (an integer)
orders(id, customer, day, amount)
visits(customer, day)            one row for each visit to the site
"""


def training_rows(con, today, horizon):
    """One row per customer who joined before `today`, sorted by id:

    (id, orders, spent, days_since_last, visits, bought)

    The features use only what happened before `today` (day < today). `spent` is 0 and
    `days_since_last` is None for those without orders. `bought` is 1 if the customer orders between
    `today` (included) and `today + horizon` (excluded), 0 otherwise.
    """
    return con.execute("""
        WITH past AS (
            SELECT customer, COUNT(*) AS n, SUM(amount) AS spent, MAX(day) AS last
            FROM orders WHERE day < :today GROUP BY customer),
        seen AS (
            SELECT customer, COUNT(*) AS n FROM visits WHERE day < :today GROUP BY customer)
        SELECT c.id, COALESCE(past.n, 0), COALESCE(past.spent, 0), :today - past.last,
               COALESCE(seen.n, 0),
               EXISTS (SELECT 1 FROM orders o WHERE o.customer = c.id
                       AND o.day >= :today AND o.day < :today + :horizon)
        FROM customers c
        LEFT JOIN past ON past.customer = c.id
        LEFT JOIN seen ON seen.customer = c.id
        WHERE c.joined < :today
        ORDER BY c.id""", {"today": today, "horizon": horizon}).fetchall()


def largest_orders(con, k):
    """The k largest orders of each customer: (customer, order id, amount), sorted by customer and
    then from the largest. With equal amounts the order with the lower id comes first."""
    return con.execute("""
        SELECT customer, id, amount FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY customer ORDER BY amount DESC, id) AS place
            FROM orders)
        WHERE place <= ? ORDER BY customer, place""", (k,)).fetchall()
