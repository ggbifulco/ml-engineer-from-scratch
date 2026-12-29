"""Starting well, and finding what does not fit

Instructions in README.md. Check your work with: python learn.py check 14
"""
import numpy as np


def kmeans_pp(X, k, rng):
    """k starting centres taken from the rows of X. The first is uniform; each next one is drawn with
    probability proportional to the squared distance from the nearest centre already chosen."""
    raise NotImplementedError("your turn")


class PCA:
    def __init__(self, k):
        self.k = k

    def fit(self, X):
        """Learn mean, directions (k, d) and ratio (k,): share of the total variance per direction.

        Fix the sign so that the largest entry (in absolute value) of each direction is positive.
        """
        raise NotImplementedError("your turn")

    def transform(self, X):
        raise NotImplementedError("your turn")

    def reconstruction_error(self, X):
        """Per-row squared distance between X and its projection: high values are unusual rows."""
        raise NotImplementedError("your turn")
