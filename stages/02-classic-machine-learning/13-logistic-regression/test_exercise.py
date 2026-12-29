from helpers import load

ex = load(__file__)

import warnings
import numpy as np
import pytest

rng = np.random.default_rng(0)
X = np.c_[np.ones(5000), rng.normal(size=(5000, 2))]
TRUE = np.array([-1.0, 2.0, -0.5])
p_true = 1 / (1 + np.exp(-X @ TRUE))
y = (rng.random(5000) < p_true).astype(int)


def test_sigmoid_is_stable():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ex.sigmoid(np.array([-1000.0, 0.0, 1000.0])).tolist() == [0, 0.5, 1]


def test_newton_converges_fast():
    w = ex.fit(X, y, steps=8)
    assert np.allclose(w, TRUE, atol=0.2)
    assert np.abs(X.T @ (ex.sigmoid(X @ w) - y) + 1e-3 * w).max() < 1e-6


def test_threshold_formula():
    assert ex.optimal_threshold(1, 1) == 0.5
    assert ex.optimal_threshold(1, 9) == pytest.approx(0.1)


def test_the_formula_beats_a_half():
    p = ex.sigmoid(X @ ex.fit(X, y))
    t = ex.optimal_threshold(5, 100)
    best = ex.expected_cost(y, p, t, 5, 100)
    assert best < ex.expected_cost(y, p, 0.5, 5, 100) / 2
    assert best <= min(ex.expected_cost(y, p, s, 5, 100) for s in np.linspace(0.01, 0.99, 99)) * 1.05


def test_cost_counts_both_errors():
    assert ex.expected_cost(np.array([0, 1, 1, 0]), np.array([.9, .1, .9, .1]), 0.5, 2, 10) == 3
