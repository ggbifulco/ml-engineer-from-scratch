"""Two models from scratch: neighbours and a wide street

Instructions in README.md. Check your work with: python learn.py check 11
"""
import numpy as np


def same_scale(X, X_new):
    """Subtract the mean of X and divide by its standard deviation, column by column.
    Use the numbers of X for X_new too. Divide by 1 the columns that never change. Return both."""
    raise NotImplementedError("your turn")


def knn(X, y, query, k):
    """The most frequent answer among the k examples nearest to `query` (Euclidean distance).
    With a tie, the tied answer that appears first, starting from the nearest example."""
    raise NotImplementedError("your turn")


def hinge_loss(w, b, X, sides, C):
    """|w|^2 / 2 + C * sum of max(0, 1 - side * (w @ x + b)). `sides` holds -1 or +1."""
    raise NotImplementedError("your turn")


def best_k(X, y, X_val, y_val, candidates):
    """The k in `candidates` with the highest accuracy on the validation data. With a tie, the largest."""
    raise NotImplementedError("your turn")
