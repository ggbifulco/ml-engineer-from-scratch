"""A training table with no cheating

Instructions in README.md. Check your work with: python learn.py check 23
"""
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
    raise NotImplementedError("your turn")


def largest_orders(con, k):
    """The k largest orders of each customer: (customer, order id, amount), sorted by customer and
    then from the largest. With equal amounts the order with the lower id comes first."""
    raise NotImplementedError("your turn")
