from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
z = rng.normal(0, 1.5, 20000)
y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(int)


def test_finds_the_overconfidence():
    assert ex.fit_temperature(z * 3, y) == pytest.approx(3, rel=0.08)
    assert ex.fit_temperature(z / 2, y) == pytest.approx(0.5, rel=0.08)


def test_temperature_improves_loss_and_keeps_ranking():
    T = ex.fit_temperature(z * 3, y)
    before, after = ex.sigmoid(z * 3), ex.sigmoid(z * 3 / T)
    assert ex.log_loss(y, after) < ex.log_loss(y, before) - 0.05
    some = np.argsort(z)[::500]
    assert (np.diff(after[some]) >= 0).all()


def test_prior_correction_restores_the_real_rate():
    real = rng.random(200000) < 0.02
    x = rng.normal(size=200000) + 2 * real
    # exact posterior for a model trained on a 50/50 mix
    p = 1 / (1 + np.exp(-(2 * x - 2)))
    assert p.mean() > 0.15
    assert ex.correct_prior(p, 0.5, 0.02).mean() == pytest.approx(0.02, abs=0.002)


def test_prior_edges():
    assert ex.correct_prior(np.array([0.0, 1.0]), 0.5, 0.01) == pytest.approx([0, 1])
    assert ex.correct_prior(0.3, 0.2, 0.2) == pytest.approx(0.3)
