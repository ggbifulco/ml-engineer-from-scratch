"""Forty labels, well spent: reference solution"""
import numpy as np


def balanced_pseudo_labels(P, per_class):
    """P[i, c] is the probability of class c for example i. The prediction of i is its most likely
    class. For each class take the `per_class` surest examples predicted as that class (fewer if
    there are not enough). Return a dict {example: class}."""
    P = np.asarray(P, float)
    guess, sure, chosen = P.argmax(1), P.max(1), {}
    for c in range(P.shape[1]):
        mine = np.flatnonzero(guess == c)
        for i in mine[np.argsort(-sure[mine], kind="stable")][:per_class]:
            chosen[int(i)] = c
    return chosen


def spread(S, labels, classes, alpha=0.95, steps=50):
    """S[i, j] is how much i takes from its neighbour j. `labels` is a dict {example: class}.
    Start from F = Y (one-hot rows for the labelled examples, zero elsewhere), repeat
    F = alpha * S @ F + (1 - alpha) * Y, and return the winning class of each example."""
    Y = np.zeros((len(S), classes))
    for i, c in labels.items():
        Y[i, c] = 1
    F = Y.copy()
    for _ in range(steps):
        F = alpha * np.asarray(S) @ F + (1 - alpha) * Y
    return F.argmax(1)


def most_uncertain(P, n, already):
    """Indices of the n examples with the smallest margin (highest probability minus the second
    highest), leaving out those in `already`. Smallest margin first."""
    top = np.sort(np.asarray(P, float), axis=1)
    margin = top[:, -1] - top[:, -2]
    return [int(i) for i in np.argsort(margin, kind="stable") if i not in set(already)][:n]


def weighted_vote(votes, trust, prior=0.5):
    """`votes`: one row per example, one column per rule, with +1 (yes), -1 (no), 0 (silent).
    `trust[j]` is the probability that rule j is right. `prior` is the share of "yes" overall.
    Return the probability of "yes" for each example (add up the log-odds, then the sigmoid)."""
    trust = np.asarray(trust, float)
    odds = np.asarray(votes) @ np.log(trust / (1 - trust)) + np.log(prior / (1 - prior))
    return 1 / (1 + np.exp(-odds))
