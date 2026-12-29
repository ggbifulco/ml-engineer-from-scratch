from helpers import load

ex = load(__file__)

import json

import numpy as np
import pytest


def test_quote():
    hours, days = ex.quote(8e9, 1e12, 256, 1e15, 0.4)
    assert hours == pytest.approx(33333.3, rel=1e-3) and days == pytest.approx(5.425, rel=1e-3)


def test_predict():
    work = np.array([1e10, 1e11, 1e12])
    assert ex.predict(work, 5 * work**-0.1, 1e14) == pytest.approx(5 * 1e14**-0.1)


def test_copies():
    a = "the museum opens at nine and closes at six every day"
    b = a.replace("six", "seven")
    c = "a completely different page about the weather in the mountains today"
    assert ex.jaccard(a, a.upper()) == 1 and ex.jaccard(a, c) == 0 and ex.jaccard("one", "one") == 0
    assert ex.jaccard(a, b) == pytest.approx(6 / 12)
    assert ex.drop_copies([a, c, b, a]) == [0, 1]
    assert ex.drop_copies([a, c, b, a], limit=0.9) == [0, 1, 2]


def test_best_interval():
    assert ex.best_interval(120, 3.1, 2) == 818
    assert ex.best_interval(0.001, 0.001, 60) == 1


def test_last_complete(tmp_path):
    assert ex.last_complete(tmp_path) is None
    for name, whole in (("step-900", True), ("step-1000", True), ("step-1100", False)):
        (tmp_path / name).mkdir()
        if whole:
            (tmp_path / name / ".metadata").write_text("x")
    assert ex.last_complete(tmp_path).name == "step-1000"


def test_resumable():
    a = ex.Resumable(10, 3, seed=5)
    first = [a.next() for _ in range(3)]
    assert len(np.unique(np.concatenate(first))) == 9  # no repeats inside an epoch
    state = json.loads(json.dumps(a.state_dict()))
    rest = [a.next() for _ in range(5)]
    b = ex.Resumable(10, 3, seed=5)
    b.load_state_dict(state)
    assert all((x == b.next()).all() for x in rest)
    assert not all((x == y).all() for x, y in zip(first, rest))  # the second epoch has another order
