from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_robust_z_by_hand():
    got = ex.robust_z([1, 2, 3, 4, 100])
    assert got == pytest.approx(np.array([2, 1, 0, 1, 97]) / 1.4826)


def test_robust_z_is_not_fooled_by_a_group_of_outliers():
    r = np.random.default_rng(0)
    x = np.r_[r.normal(50, 2, 90), np.full(10, 90.0)]
    ordinary = np.abs(x - x.mean()) / x.std()
    assert (ordinary[90:] < 3.5).all() and (ex.robust_z(x)[90:] > 10).all()


def test_robust_z_when_almost_everything_is_equal():
    assert list(ex.robust_z([5, 5, 5, 5, 9])) == [0, 0, 0, 0, np.inf]


def test_the_lonely_point_needs_few_cuts():
    X = np.array([[1, 1], [2, 1], [1, 2], [2, 2], [9, 9]])
    cuts = [(0, 5), (1, 1.5), (0, 1.5)]
    assert ex.isolation_depth(X, X[4], cuts) == 1
    assert ex.isolation_depth(X, X[0], cuts) == 3
    assert ex.isolation_depth(X, X[0], cuts[:2]) == 2


def test_threshold():
    scores = np.random.default_rng(1).permutation(100) / 10
    for checks in (0, 1, 7):
        assert (scores > ex.threshold_for(scores, checks)).sum() == checks


def test_incidents():
    assert [tuple(e) for e in ex.incidents([1, 2, 3, 20, 26, 40], 6)] == [(1, 3), (20, 26), (40, 40)]
    assert [tuple(e) for e in ex.incidents([0, 5, 10, 15], 5)] == [(0, 15)]
    assert list(ex.incidents([], 6)) == []
