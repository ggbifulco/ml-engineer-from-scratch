"""Choosing the right penalty: reference solution"""
import numpy as np


def fit(X, y, ridge):
    """Weights (d + 1,): intercept first, then one per column. The intercept is not penalised."""
    Z = np.c_[np.ones(len(X)), X]
    P = ridge * np.eye(Z.shape[1])
    P[0, 0] = 0
    return np.linalg.solve(Z.T @ Z + P, Z.T @ y)


def loo_errors(X, y, ridge):
    """Leave-one-out prediction errors y_i - prediction_without_i, from a single fit.

    H = Z (ZᵀZ + P)⁻¹ Zᵀ maps y to the predictions; the error is residual_i / (1 - H_ii).
    """
    Z = np.c_[np.ones(len(X)), X]
    P = ridge * np.eye(Z.shape[1])
    P[0, 0] = 0
    H = Z @ np.linalg.solve(Z.T @ Z + P, Z.T)
    return (y - H @ y) / (1 - np.diag(H))


def choose_ridge(X, y, candidates):
    """The candidate with the smallest leave-one-out mean squared error."""
    return min(candidates, key=lambda r: np.mean(loo_errors(X, y, r) ** 2))
