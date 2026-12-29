"""Forty labels, well spent

Instructions in README.md. Check your work with: python learn.py check 31
"""
import numpy as np


def balanced_pseudo_labels(P, per_class):
    """P[i, c] is the probability of class c for example i. The prediction of i is its most likely
    class. For each class take the `per_class` surest examples predicted as that class (fewer if
    there are not enough). Return a dict {example: class}."""
    raise NotImplementedError("your turn")


def spread(S, labels, classes, alpha=0.95, steps=50):
    """S[i, j] is how much i takes from its neighbour j. `labels` is a dict {example: class}.
    Start from F = Y (one-hot rows for the labelled examples, zero elsewhere), repeat
    F = alpha * S @ F + (1 - alpha) * Y, and return the winning class of each example."""
    raise NotImplementedError("your turn")


def most_uncertain(P, n, already):
    """Indices of the n examples with the smallest margin (highest probability minus the second
    highest), leaving out those in `already`. Smallest margin first."""
    raise NotImplementedError("your turn")


def weighted_vote(votes, trust, prior=0.5):
    """`votes`: one row per example, one column per rule, with +1 (yes), -1 (no), 0 (silent).
    `trust[j]` is the probability that rule j is right. `prior` is the share of "yes" overall.
    Return the probability of "yes" for each example (add up the log-odds, then the sigmoid)."""
    raise NotImplementedError("your turn")
