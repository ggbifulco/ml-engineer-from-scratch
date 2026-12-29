from helpers import load

ex = load(__file__)

import json

import pytest


def add(state, i):
    return state + i


def test_train_and_checkpoint(tmp_path):
    assert ex.train(add, 0, 10, 4, tmp_path) == 45
    assert json.loads((tmp_path / "checkpoint.json").read_text()) == {"done": 10, "state": 45}


def test_resume_after_an_interruption(tmp_path):
    ran = []

    def fragile(state, i):
        if i == 7 and 7 not in ran:
            ran.append(7)
            raise KeyboardInterrupt
        ran.append(i)
        return state + i
    with pytest.raises(KeyboardInterrupt):
        ex.train(fragile, 0, 10, 3, tmp_path)
    assert json.loads((tmp_path / "checkpoint.json").read_text())["done"] == 6
    ran.clear()
    ran.append(7)
    assert ex.train(fragile, 0, 10, 3, tmp_path) == 45
    assert ran == [7, 6, 7, 8, 9]


def test_a_crash_while_saving_leaves_the_old_file(tmp_path, monkeypatch):
    ex.train(add, 0, 4, 2, tmp_path)

    def crash(*a, **k):
        raise OSError("machine taken away")
    monkeypatch.setattr(ex.os, "replace", crash)
    with pytest.raises(OSError):
        ex.train(add, 0, 8, 2, tmp_path)
    assert json.loads((tmp_path / "checkpoint.json").read_text()) == {"done": 4, "state": 6}


def test_cheapest():
    prices = {"hour": .276, "second": .00008}
    name, cost = ex.cheapest(1_000_000, .2, 86_400, prices)
    assert name == "batch" and cost == pytest.approx(15.33, abs=.01)
    assert ex.cheapest(1_000_000, .2, 30, prices) == ("serverless", pytest.approx(16))
    assert ex.cheapest(1_000_000, .2, .5, prices) == ("always on", pytest.approx(402.96))
    assert ex.cheapest(50_000_000, .2, 30, prices)[0] == "always on"


def filled():
    r = ex.Registry()
    assert r.champion is None
    assert r.register({"auc": .74, "speed": 100}, "2026-10", "ada") == 1
    r.approve(1, "bruno")
    r.promote(1)
    return r


def test_rules():
    r = filled()
    with pytest.raises(ValueError):
        r.register({"auc": .9}, "", "ada")
    n = r.register({"auc": .76, "speed": 98}, "2026-11", "ada")
    assert n == 2
    with pytest.raises(PermissionError):
        r.promote(n)
    with pytest.raises(PermissionError):
        r.approve(n, "ada", slack=5)
    with pytest.raises(ValueError):
        r.approve(n, "bruno")
    with pytest.raises(PermissionError):
        r.promote(n)
    r.approve(n, "bruno", slack=5)
    r.promote(n)
    assert r.champion == 2 and r.versions[1]["approved_by"] == "bruno"


def test_a_missing_metric_is_not_a_pass():
    r = filled()
    n = r.register({"auc": .9}, "2026-11", "ada")
    with pytest.raises(ValueError):
        r.approve(n, "bruno", slack=5)


def test_rollback():
    r = filled()
    with pytest.raises(ValueError):
        r.rollback()
    n = r.register({"auc": .8, "speed": 120}, "2026-11", "carla")
    r.approve(n, "bruno")
    r.promote(n)
    r.promote(n)
    assert r.rollback() == 1 and r.champion == 1
    assert len(r.versions) == 2
