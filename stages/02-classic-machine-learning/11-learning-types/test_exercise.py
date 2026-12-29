from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_scale_uses_only_the_first_data():
    A, B = ex.same_scale([[0, 100], [2, 300]], [[4, 200]])
    assert np.allclose(A, [[-1, -1], [1, 1]])
    assert np.allclose(B, [[3, 0]])


def test_scale_with_a_constant_column():
    A, B = ex.same_scale([[5, 1], [5, 3]], [[6, 2]])
    assert np.allclose(A[:, 0], 0) and np.allclose(B, [[1, 0]])


def test_knn_majority():
    X, y = [[0], [1], [2], [10]], ["a", "b", "b", "a"]
    assert ex.knn(X, y, [0.1], 1) == "a"
    assert ex.knn(X, y, [0.1], 3) == "b"


def test_knn_tie_goes_to_the_nearest():
    assert ex.knn([[0], [1], [2], [3]], ["z", "a", "a", "z"], [0], 4) == "z"
    assert ex.knn([[0], [1]], ["b", "a"], [0], 2) == "b"


def test_hinge_loss_by_hand():
    X, sides = [[2, 0], [0.5, 0], [-1, 0]], [1, 1, 1]
    assert ex.hinge_loss([1, 0], 0, X, sides, 1) == pytest.approx(0.5 + 0 + 0.5 + 2)
    assert ex.hinge_loss([1, 0], 0, X, sides, 10) == pytest.approx(0.5 + 25)
    assert ex.hinge_loss([1, 0], 1, X, [1, 1, -1], 1) == pytest.approx(0.5 + 1)


def test_best_k_prefers_more_neighbours_against_noise():
    r = np.random.default_rng(0)
    X = np.r_[r.normal(-1, 1, (150, 2)), r.normal(1, 1, (150, 2))]
    y = np.r_[np.zeros(150, int), np.ones(150, int)]
    y = np.where(r.random(300) < 0.25, 1 - y, y)
    V = np.r_[r.normal(-1, 1, (100, 2)), r.normal(1, 1, (100, 2))]
    assert ex.best_k(X, y, V, [0] * 100 + [1] * 100, [1, 25]) == 25


def test_best_k_tie():
    X, y = [[0], [1], [10], [11]], [0, 0, 1, 1]
    assert ex.best_k(X, y, [[0.4], [10.4]], [0, 1], [1, 2, 3]) == 3
