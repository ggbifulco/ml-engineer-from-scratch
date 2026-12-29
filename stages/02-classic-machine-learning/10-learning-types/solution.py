"""Two models from scratch: neighbours and a wide street: reference solution"""
import numpy as np


def same_scale(X, X_new):
    """Subtract the mean of X and divide by its standard deviation, column by column.
    Use the numbers of X for X_new too. Divide by 1 the columns that never change. Return both."""
    X, X_new = np.asarray(X, float), np.asarray(X_new, float)
    mean, std = X.mean(0), X.std(0)
    std = np.where(std == 0, 1, std)
    return (X - mean) / std, (X_new - mean) / std


def knn(X, y, query, k):
    """The most frequent answer among the k examples nearest to `query` (Euclidean distance).
    With a tie, the tied answer that appears first, starting from the nearest example."""
    d = ((np.asarray(X, float) - np.asarray(query, float)) ** 2).sum(1)
    votes = [y[i] for i in np.argsort(d, kind="stable")[:k]]
    return max(votes, key=votes.count)


def hinge_loss(w, b, X, sides, C):
    """|w|^2 / 2 + C * sum of max(0, 1 - side * (w @ x + b)). `sides` holds -1 or +1."""
    w = np.asarray(w, float)
    margin = np.asarray(sides) * (np.asarray(X, float) @ w + b)
    return float(w @ w / 2 + C * np.maximum(0, 1 - margin).sum())


def best_k(X, y, X_val, y_val, candidates):
    """The k in `candidates` with the highest accuracy on the validation data. With a tie, the largest."""
    right = lambda k: sum(knn(X, y, q, k) == a for q, a in zip(X_val, y_val))
    return max(candidates, key=lambda k: (right(k), k))
