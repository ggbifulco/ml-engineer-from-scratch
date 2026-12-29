"""From the model to the cheapest decision

Instructions in README.md. Check your work with: python learn.py check 13
"""
import numpy as np


def sigmoid(z):
    """Stable for any z, without overflow warnings."""
    raise NotImplementedError("your turn")


def fit(X, y, l2=1e-3, steps=25):
    """Newton's method for sum of log-losses + l2/2 |w|² (all weights, X already has its column of ones).

    gradient = Xᵀ(p - y) + l2 w,  Hessian = Xᵀ diag(p(1-p)) X + l2 I
    """
    raise NotImplementedError("your turn")


def optimal_threshold(cost_fp, cost_fn):
    """Act when p >= threshold: the p at which acting and not acting have the same expected cost."""
    raise NotImplementedError("your turn")


def expected_cost(y, p, threshold, cost_fp, cost_fn):
    """Average cost per case of acting when p >= threshold."""
    raise NotImplementedError("your turn")
