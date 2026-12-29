"""Estimating an effect without an experiment: reference solution"""
import numpy as np


def adjust(y, t, group):
    """t is boolean. (effect averaged over the people of the usable groups, share of people left out)."""
    total, people = 0.0, 0
    for g in np.unique(group):
        here = group == g
        a, b = y[here & t], y[here & ~t]
        if len(a) and len(b):
            total += (a.mean() - b.mean()) * here.sum()
            people += here.sum()
    return total / people, 1 - people / len(y)


def ipw(y, t, p, clip=0.05):
    """Weighted mean of the treated minus weighted mean of the others."""
    p = np.clip(p, clip, 1 - clip)
    a, b = t / p, ~t / (1 - p)
    return (a * y).sum() / a.sum() - (b * y).sum() / b.sum()


def did(treated_before, treated_after, other_before, other_after):
    """Four arrays of results."""
    return (np.mean(treated_after) - np.mean(treated_before)) - (np.mean(other_after) - np.mean(other_before))


def rdd(x, y, cut, width):
    """Jump of y at x = cut, with a straight line on each side, using only |x - cut| < width. x == cut belongs to the right."""
    z = x - cut
    left, right = (z < 0) & (z > -width), (z >= 0) & (z < width)
    return np.polyfit(z[right], y[right], 1)[1] - np.polyfit(z[left], y[left], 1)[1]


def to_adjust(arrows, treatment, result):
    """arrows: [(cause, effect)], without cycles. Sorted list of the common causes."""

    def reaches(a, b, avoid=None):
        return any(y == b or (y != avoid and reaches(y, b, avoid)) for x, y in arrows if x == a)

    names = {n for pair in arrows for n in pair} - {treatment, result}
    return sorted(n for n in names if reaches(n, treatment, result) and reaches(n, result, treatment))


def uplift_profit(with_it, without_it, real_effect, cost):
    """with_it, without_it: two predictions for each person. (share of people who get it, total real gain minus the cost)."""
    send = with_it - without_it > cost
    return send.mean(), (real_effect[send] - cost).sum()
