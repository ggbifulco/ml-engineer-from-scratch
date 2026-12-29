"""Raises an alarm when the payments no longer look like those of the training"""
import numpy as np


def distance(a, b, bins=10):
    """Population stability index between two samples of a feature. Above 0.2: they are different"""
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p, q = np.histogram(a, edges)[0] / len(a) + 1e-3, np.histogram(b, edges)[0] / len(b) + 1e-3
    return float(((p - q) * np.log(p / q)).sum())


class Monitor:
    def __init__(self, reference):
        self.reference = reference

    def week(self, X):
        """X: the features of the last week. True if someone should look"""
        alarm = any(distance(self.reference[:, k], X[:, k]) > 0.2 for k in range(X.shape[1]))
        self.reference = X
        return alarm
