"""From the model to the cheapest decision: reference solution"""
import numpy as np


def sigmoid(z):
    """Stable for any z, without overflow warnings."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1 + e)
    return out


def fit(X, y, l2=1e-3, steps=25):
    """Newton's method for sum of log-losses + l2/2 |w|² (all weights, X already has its column of ones).

    gradient = Xᵀ(p - y) + l2 w,  Hessian = Xᵀ diag(p(1-p)) X + l2 I
    """
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, grad)
    return w


def optimal_threshold(cost_fp, cost_fn):
    """Act when p >= threshold: the p at which acting and not acting have the same expected cost."""
    return cost_fp / (cost_fp + cost_fn)


def expected_cost(y, p, threshold, cost_fp, cost_fn):
    """Average cost per case of acting when p >= threshold."""
    act = p >= threshold
    return float(np.mean(np.where(act & (y == 0), cost_fp, 0) + np.where(~act & (y == 1), cost_fn, 0)))
