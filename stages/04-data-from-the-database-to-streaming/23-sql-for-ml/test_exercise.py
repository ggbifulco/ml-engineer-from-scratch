from helpers import load

ex = load(__file__)

import random
import sqlite3

import pytest


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.executescript("""
        CREATE TABLE customers(id INTEGER, joined INTEGER);
        CREATE TABLE orders(id INTEGER, customer INTEGER, day INTEGER, amount REAL);
        CREATE TABLE visits(customer INTEGER, day INTEGER);
        INSERT INTO customers VALUES (1, 0), (2, 5), (3, 8), (4, 20);
        INSERT INTO orders VALUES (1, 1, 2, 10), (2, 1, 7, 30), (3, 1, 10, 99), (4, 2, 14, 5), (5, 2, 9, 30),
                                  (6, 2, 30, 7), (7, 1, 3, 30);
        INSERT INTO visits VALUES (1, 1), (1, 2), (1, 7), (1, 10), (3, 9), (3, 9);
    """)
    return c


def test_only_the_past_and_no_double_counting(con):
    assert con is not None
    rows = {r[0]: tuple(r[1:]) for r in ex.training_rows(con, today=10, horizon=5)}
    assert rows[1] == (3, 70, 3, 3, 1)
    assert rows[2] == (1, 30, 1, 0, 1)


def test_customers_without_orders_stay(con):
    rows = ex.training_rows(con, today=10, horizon=5)
    assert [r[0] for r in rows] == [1, 2, 3]
    assert tuple(rows[2]) == (3, 0, 0, None, 2, 0)


def test_edges_of_the_label(con):
    bought = lambda today, horizon: {r[0]: r[5] for r in ex.training_rows(con, today, horizon)}
    assert bought(10, 4)[2] == 0 and bought(10, 5)[2] == 1
    assert bought(14, 1)[2] == 1 and bought(15, 5)[2] == 0


def test_largest_orders(con):
    rows = [tuple(r) for r in ex.largest_orders(con, 2)]
    assert rows == [(1, 3, 99), (1, 2, 30), (2, 5, 30), (2, 6, 7)]
    assert [r[1] for r in ex.largest_orders(con, 3) if r[0] == 1] == [3, 2, 7]


def test_against_plain_python():
    r, c = random.Random(1), sqlite3.connect(":memory:")
    c.executescript("CREATE TABLE customers(id, joined); CREATE TABLE visits(customer, day);"
                    "CREATE TABLE orders(id, customer, day, amount);")
    customers = [(i, r.randrange(60)) for i in range(40)]
    orders = [(i, r.randrange(40), r.randrange(100), r.randrange(1, 50)) for i in range(400)]
    visits = [(r.randrange(40), r.randrange(100)) for _ in range(600)]
    c.executemany("INSERT INTO customers VALUES (?, ?)", customers)
    c.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    c.executemany("INSERT INTO visits VALUES (?, ?)", visits)
    want = []
    for i, joined in customers:
        if joined < 50:
            mine = [o for o in orders if o[1] == i and o[2] < 50]
            want.append((i, len(mine), sum(o[3] for o in mine), 50 - max(o[2] for o in mine) if mine else None,
                         sum(v[0] == i and v[1] < 50 for v in visits),
                         int(any(o[1] == i and 50 <= o[2] < 57 for o in orders))))
    assert [tuple(x) for x in ex.training_rows(c, 50, 7)] == want
