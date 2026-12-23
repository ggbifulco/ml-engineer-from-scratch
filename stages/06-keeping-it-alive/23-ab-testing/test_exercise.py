from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
N = 4000
before = rng.gamma(2, 50, N)
group = rng.integers(0, 2, N)
metric = before * 0.9 + rng.normal(0, 20, N) + 4 * group


def test_sample_ratio():
    assert ex.ratio_mismatch_p(5000, 5050) > 0.5
    assert ex.ratio_mismatch_p(50_000, 51_500) < 0.001
    assert ex.ratio_mismatch_p(9000, 1000, share_b=0.1) == pytest.approx(1)


def test_cuped_keeps_the_mean_and_cuts_variance():
    adj = ex.cuped(metric, before)
    assert adj.mean() == pytest.approx(metric.mean())
    assert adj.var() < metric.var() / 5


def test_same_effect_narrower_interval():
    d1, lo1, hi1 = ex.effect(metric[group == 0], metric[group == 1])
    adj = ex.cuped(metric, before)
    d2, lo2, hi2 = ex.effect(adj[group == 0], adj[group == 1])
    assert lo1 < 0 < hi1, "the raw metric can't see the effect"
    assert lo2 > 0 and lo2 < 4 < hi2
    assert (hi2 - lo2) < (hi1 - lo1) / 2


def test_constant_covariate():
    assert (ex.cuped([1, 2, 3], [5, 5, 5]) == [1, 2, 3]).all()


def test_interval_arithmetic():
    d, lo, hi = ex.effect([0, 2], [3, 5])
    assert d == 3 and hi - d == pytest.approx(1.96 * np.sqrt(2)) and d - lo == pytest.approx(hi - d)
