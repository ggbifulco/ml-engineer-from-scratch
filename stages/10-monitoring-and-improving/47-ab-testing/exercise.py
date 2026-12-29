"""Reading an A/B test without being fooled

Instructions in README.md. Check your work with: python learn.py check 47
"""
import math

import numpy as np


def ratio_mismatch_p(n_a, n_b, share_b=0.5):
    """Two-sided p-value that the observed split comes from the planned one (normal approximation
    of the binomial, no continuity correction). Below 0.001: stop, something is broken."""
    raise NotImplementedError("your turn")


def cuped(metric, before):
    """metric - theta * (before - mean(before)), theta = cov(metric, before) / var(before).

    `before` was measured before the experiment. If it is constant return metric unchanged.
    """
    raise NotImplementedError("your turn")


def effect(a, b, z=1.96):
    """(difference of means b - a, low, high) with a normal interval; sample variances use n - 1."""
    raise NotImplementedError("your turn")
