"""An alarm that does not waste your time

Instructions in README.md. Check your work with: python learn.py check 20
"""
import numpy as np


def robust_z(x):
    """|value - median| / (1.4826 * MAD) for every value, where MAD is the median of
    |value - median|. If MAD is 0: 0 for the values equal to the median, np.inf for the others."""
    raise NotImplementedError("your turn")


def isolation_depth(X, x, cuts):
    """How many cuts are used until x is alone. `cuts` is a list of (column, value): each cut keeps
    the points on the same side as x (side: point[column] < value). Stop as soon as at most one
    point of X is left on its side. If the cuts run out, return their number."""
    raise NotImplementedError("your turn")


def threshold_for(normal_scores, checks):
    """The threshold for which exactly `checks` of the normal scores (all different) are above it,
    strictly. It is one of the scores. With `checks` = 0, the highest score."""
    raise NotImplementedError("your turn")


def incidents(alarms, gap):
    """Join the alarms (hours, in increasing order) into episodes (first, last): a new episode
    starts when more than `gap` hours have passed since the previous alarm."""
    raise NotImplementedError("your turn")
