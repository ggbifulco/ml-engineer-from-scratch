"""Reading an A/B test without being fooled: reference solution"""
import math

import numpy as np


def ratio_mismatch_p(n_a, n_b, share_b=0.5):
    """Two-sided p-value that the observed split comes from the planned one (normal approximation
    of the binomial, no continuity correction). Below 0.001: stop, something is broken."""
    n = n_a + n_b
    z = (n_b - n * share_b) / math.sqrt(n * share_b * (1 - share_b))
    return math.erfc(abs(z) / math.sqrt(2))


def cuped(metric, before):
    """metric - theta * (before - mean(before)), theta = cov(metric, before) / var(before).

    `before` was measured before the experiment. If it is constant return metric unchanged.
    """
    metric, before = np.asarray(metric, float), np.asarray(before, float)
    centred = before - before.mean()
    var = (centred ** 2).mean()
    if var == 0:
        return metric
    return metric - ((metric - metric.mean()) * centred).mean() / var * centred


def effect(a, b, z=1.96):
    """(difference of means b - a, low, high) with a normal interval; sample variances use n - 1."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b.mean() - a.mean()
    half = z * math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(d), float(d - half), float(d + half)
