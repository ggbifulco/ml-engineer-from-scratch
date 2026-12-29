from helpers import load

ex = load(__file__)

import random

import pytest


def test_ucb():
    assert ex.ucb_choice([3, 0, 1], [4, 0, 1], 6) == 1
    assert ex.ucb_choice([30, 2], [50, 4], 54) == 1
    assert ex.ucb_choice([300, 200], [500, 400], 900) == 0


def test_return():
    assert ex.discounted_return([-1] * 6 + [10], .95) == pytest.approx(2.05, abs=.01)
    assert ex.discounted_return([5, 100], 0) == 5
    assert ex.discounted_return([], .9) == 0


def test_value_of_a_short_corridor():
    rules = {"a": {"go": [(1, -1, "b")], "stay": [(1, 0, "a")]}, "b": {"go": [(1, 10, None)]}}
    V, best = ex.value_iteration(rules, .9)
    assert V == pytest.approx({"a": 8, "b": 10}) and best == {"a": "go", "b": "go"}


def test_risk_changes_the_choice():
    def rules(slip):
        return {"start": {"short": [(1 - slip, 10, None), (slip, -30, None)], "long": [(1, 6, None)]}}
    assert ex.value_iteration(rules(.05), .9)[1] == {"start": "short"}
    assert ex.value_iteration(rules(.2), .9)[1] == {"start": "long"}


def test_a_state_that_never_ends():
    V, _ = ex.value_iteration({"s": {"wait": [(1, 1, "s")]}}, .9)
    assert V["s"] == pytest.approx(10)


def test_q_update_by_hand():
    Q = {"s": {"l": 2.0, "r": 0.0}, "t": {"l": 6.0, "r": 1.0}}
    assert ex.q_update(Q, "s", "l", -1, "t", False, .1, .95) == pytest.approx(2.7)
    assert Q["s"] == {"l": pytest.approx(2.27), "r": 0.0}
    assert ex.q_update(Q, "s", "r", 10, "t", True, .5, .95) == pytest.approx(10)
    assert Q["s"]["r"] == pytest.approx(5) and Q["t"] == {"l": 6.0, "r": 1.0}


def test_q_learning_finds_the_way():
    r = random.Random(0)
    Q = {c: {"left": 0.0, "right": 0.0} for c in range(5)}
    for _ in range(500):
        cell, end = 0, False
        while not end:
            a = r.choice(["left", "right"])
            new = max(cell - 1, 0) if a == "left" else cell + 1
            end = new == 5
            ex.q_update(Q, cell, a, 10 if end else -1, new, end, .2, .9)
            cell = new
    assert all(q["right"] > q["left"] for q in Q.values())
    assert Q[4]["right"] == pytest.approx(10)
