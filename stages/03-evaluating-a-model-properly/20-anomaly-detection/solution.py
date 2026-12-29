"""An alarm that does not waste your time: reference solution"""
import numpy as np


def robust_z(x):
    """|value - median| / (1.4826 * MAD) for every value, where MAD is the median of
    |value - median|. If MAD is 0: 0 for the values equal to the median, np.inf for the others."""
    far = np.abs(np.asarray(x, float) - np.median(x))
    mad = np.median(far)
    if mad == 0:
        return np.where(far == 0, 0.0, np.inf)
    return far / (1.4826 * mad)


def isolation_depth(X, x, cuts):
    """How many cuts are used until x is alone. `cuts` is a list of (column, value): each cut keeps
    the points on the same side as x (side: point[column] < value). Stop as soon as at most one
    point of X is left on its side. If the cuts run out, return their number."""
    left = np.asarray(X, float)
    for used, (column, value) in enumerate(cuts):
        if len(left) <= 1:
            return used
        left = left[(left[:, column] < value) == (x[column] < value)]
    return len(cuts)


def threshold_for(normal_scores, checks):
    """The threshold for which exactly `checks` of the normal scores (all different) are above it,
    strictly. It is one of the scores. With `checks` = 0, the highest score."""
    return float(np.sort(normal_scores)[::-1][checks])


def incidents(alarms, gap):
    """Join the alarms (hours, in increasing order) into episodes (first, last): a new episode
    starts when more than `gap` hours have passed since the previous alarm."""
    episodes = []
    for hour in alarms:
        if episodes and hour - episodes[-1][1] <= gap:
            episodes[-1] = (episodes[-1][0], hour)
        else:
            episodes.append((hour, hour))
    return episodes
