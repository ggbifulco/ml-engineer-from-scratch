from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_mase():
    history = [10, 20, 12, 22, 14, 24]
    assert ex.mase([16, 26], [14, 24], history, 2) == 1
    assert ex.mase([16, 26], [16, 26], history, 2) == 0
    big = np.array(history) * 1000
    assert ex.mase([16000, 26000], [15000, 25000], big, 2) == pytest.approx(0.5)


def test_pinball_is_asymmetric():
    assert ex.pinball([10], [8], 0.9) == pytest.approx(1.8)
    assert ex.pinball([8], [10], 0.9) == pytest.approx(0.2)


def test_the_right_quantile_minimises_pinball():
    y = np.random.default_rng(0).exponential(size=20000)
    grid = np.linspace(0, 5, 101)
    best = grid[np.argmin([ex.pinball(y, np.full_like(y, g), 0.8) for g in grid])]
    assert best == pytest.approx(np.quantile(y, 0.8), abs=0.06)


def test_conformal_width():
    low, high = ex.conformal([3, -1, 2, -4], [10.0], 0.6)
    assert (low[0], high[0]) == (7, 13)
    assert np.isinf(ex.conformal([1, 2], [10.0], 0.9)[1][0])


def test_conformal_covers_even_with_a_poor_model():
    rng, hits = np.random.default_rng(1), []
    for _ in range(400):
        errors = rng.standard_t(2, 51) + 3  # biased, heavy tails
        low, high = ex.conformal(errors[:50], np.zeros(1), 0.8)
        hits.append(low[0] <= errors[50] <= high[0])
    assert 0.74 < np.mean(hits) < 0.88
