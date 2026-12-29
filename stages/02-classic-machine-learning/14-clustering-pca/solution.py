"""Starting well, and finding what does not fit: reference solution"""
import numpy as np


def kmeans_pp(X, k, rng):
    """k starting centres taken from the rows of X. The first is uniform; each next one is drawn with
    probability proportional to the squared distance from the nearest centre already chosen."""
    centres = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d = np.min([((X - c) ** 2).sum(1) for c in centres], axis=0)
        p = d / d.sum() if d.sum() > 0 else None
        centres.append(X[rng.choice(len(X), p=p)])
    return np.array(centres)


class PCA:
    def __init__(self, k):
        self.k = k

    def fit(self, X):
        """Learn mean, directions (k, d) and ratio (k,): share of the total variance per direction.

        Fix the sign so that the largest entry (in absolute value) of each direction is positive.
        """
        self.mean = X.mean(0)
        _, s, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.directions = Vt[:self.k]
        biggest = np.abs(self.directions).argmax(1)
        self.directions = self.directions * np.sign(self.directions[np.arange(len(biggest)), biggest])[:, None]
        self.ratio = (s ** 2 / (s ** 2).sum())[:self.k]
        return self

    def transform(self, X):
        return (X - self.mean) @ self.directions.T

    def reconstruction_error(self, X):
        """Per-row squared distance between X and its projection: high values are unusual rows."""
        back = self.transform(X) @ self.directions + self.mean
        return ((X - back) ** 2).sum(1)
