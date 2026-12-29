from helpers import load

ex = load(__file__)

import numpy as np
import pytest

R = np.random.default_rng(0)
BACK = R.normal(size=(50, 4))


def curved(x):
    return x[:, 0] * x[:, 1] + 2 * x[:, 2]


def test_linear_model_is_exact_with_one_order():
    w = np.array([1., -2., 0., 3.])
    me = np.array([1., 1., 1., 1.])
    start, v = ex.sampled_shapley(lambda x: x @ w, me, BACK, 1, np.random.default_rng(0))
    assert start == pytest.approx((BACK @ w).mean())
    assert np.allclose(v, w * (me - BACK.mean(0)))


def test_values_always_add_up():
    me = np.array([2., 3., 1., 5.])
    for orders in (1, 3, 20):
        start, v = ex.sampled_shapley(curved, me, BACK, orders, np.random.default_rng(orders))
        assert start + v.sum() == pytest.approx(curved(me[None])[0])
        assert v[3] == pytest.approx(0)


def test_joint_credit_is_shared():
    me = np.array([2., 3., 0., 0.])
    _, v = ex.sampled_shapley(lambda x: x[:, 0] * x[:, 1], me, np.zeros((5, 4)), 4000, np.random.default_rng(1))
    assert v == pytest.approx([3, 3, 0, 0], abs=.2)


def test_few_calls_and_the_background_is_untouched():
    calls, before = [], BACK.copy()

    def counted(x):
        calls.append(1)
        return curved(x)
    ex.sampled_shapley(counted, np.ones(4), BACK, 10, np.random.default_rng(0))
    assert len(calls) <= 41
    assert (BACK == before).all()


def test_group_report():
    repaid = [1] * 40 + [0] * 10 + [1] * 30 + [0] * 30
    approved = [1] * 30 + [0] * 10 + [1] * 10 + [1] * 15 + [0] * 45
    r = ex.group_report(repaid, approved, ["A"] * 50 + ["B"] * 60)
    assert r["A"] == {"approved": .8, "good_approved": .75, "approved_good": .75}
    assert r["B"] == {"approved": .25, "good_approved": .5, "approved_good": None}


def test_smallest_change():
    model = lambda x: x[:, 0] + x[:, 1]
    moves = [(0, 5, 10), (0, 9, 30), (1, 4, 15), (1, 9, 25)]
    assert ex.smallest_change(model, [1, 1], moves, 2) == []
    assert ex.smallest_change(model, [1, 1], moves, 6) == [(0, 5, 10)]
    assert ex.smallest_change(model, [1, 1], moves, 9) == [(1, 9, 25)]
    assert sorted(ex.smallest_change(model, [1, 1], moves, 13)) == [(0, 5, 10), (1, 9, 25)]
    assert ex.smallest_change(model, [1, 1], moves, 50) is None
