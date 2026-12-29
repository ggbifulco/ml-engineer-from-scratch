"""Choosing the right penalty

Instructions in README.md. Check your work with: python learn.py check 11
"""
import numpy as np


def fit(X, y, ridge):
    """Weights (d + 1,): intercept first, then one per column. The intercept is not penalised."""
    raise NotImplementedError("your turn")


def loo_errors(X, y, ridge):
    """Leave-one-out prediction errors y_i - prediction_without_i, from a single fit.

    H = Z (ZᵀZ + P)⁻¹ Zᵀ maps y to the predictions; the error is residual_i / (1 - H_ii).
    """
    raise NotImplementedError("your turn")


def choose_ridge(X, y, candidates):
    """The candidate with the smallest leave-one-out mean squared error."""
    raise NotImplementedError("your turn")
