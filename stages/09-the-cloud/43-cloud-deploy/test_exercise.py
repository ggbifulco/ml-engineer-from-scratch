from helpers import load

ex = load(__file__)

import pytest


@pytest.mark.parametrize("arrivals,seconds,each,full,n", [(10, 8, 40, 0.7, 3), (10, 4, 40, 0.7, 2), (0, 8, 40, 0.7, 1), (6, 10, 25, 0.6, 4), (7, 4, 40, 0.7, 1)])
def test_copies(arrivals, seconds, each, full, n):
    assert ex.copies(arrivals, seconds, each, full) == n


def test_reconcile():
    want = {"copies": 3, "version": "v2"}
    assert ex.reconcile(want, {}) == ([], 3)
    assert ex.reconcile(want, {"a": "v2", "b": "v2", "c": "v2"}) == ([], 0)
    assert ex.reconcile(want, {"a": "v2", "b": "v1"}) == (["b"], 2)
    assert ex.reconcile(want, {n: "v2" for n in "abcde"}) == (["d", "e"], 0)


def test_reconcile_reaches_calm():
    want, running, n = {"copies": 3, "version": "v2"}, {"x": "v1", "y": "v2"}, 0
    for _ in range(2):
        stop, start = ex.reconcile(want, running)
        for name in stop: del running[name]
        for _ in range(start): n += 1; running[f"new{n}"] = "v2"
    assert ex.reconcile(want, running) == ([], 0) and len(running) == 3


@pytest.mark.parametrize("now,measured,target,expected", [(2, 56, 28, 4), (4, 28, 28, 4), (4, 30, 28, 4), (4, 14, 28, 2), (5, 300, 28, 10), (3, 1, 28, 2), (3, 40, 28, 5)])
def test_autoscale(now, measured, target, expected):
    assert ex.autoscale(now, measured, target, least=2, most=10) == expected


STATE = {"api": {"image": "v1", "region": "eu"}, "db": {"region": "eu", "size": 10}, "old": {"size": 1}}


def test_plan():
    wanted = {"api": {"image": "v2", "region": "eu"}, "db": {"region": "eu", "size": 10}, "cache": {"size": 1}}
    assert ex.plan(wanted, STATE, ["region"], ["db"]) == {"api": "update", "cache": "create", "old": "destroy"}


def test_plan_sees_replacements_and_protects():
    wanted = {**STATE, "db": {"region": "it", "size": 20}}
    assert ex.plan(wanted, STATE, ["region"], []) == {"db": "replace"}
    with pytest.raises(ValueError, match="db"):
        ex.plan(wanted, STATE, ["region"], ["db"])
    with pytest.raises(ValueError, match="db"):
        ex.plan({k: v for k, v in STATE.items() if k != "db"}, STATE, [], ["db"])


def test_plan_sees_properties_added_or_removed():
    assert ex.plan({"api": {"image": "v1"}}, {"api": {"image": "v1", "region": "eu"}}, [], []) == {"api": "update"}
