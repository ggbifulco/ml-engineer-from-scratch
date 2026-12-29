"""Estimating an effect without an experiment

Instructions in README.md. Check your work with: python learn.py check 48
"""
import numpy as np


def adjust(y, t, group):
    """t is boolean. (effect averaged over the people of the usable groups, share of people left out)."""
    raise NotImplementedError("your turn")


def ipw(y, t, p, clip=0.05):
    """Weighted mean of the treated minus weighted mean of the others."""
    raise NotImplementedError("your turn")


def did(treated_before, treated_after, other_before, other_after):
    """Four arrays of results."""
    raise NotImplementedError("your turn")


def rdd(x, y, cut, width):
    """Jump of y at x = cut, with a straight line on each side, using only |x - cut| < width. x == cut belongs to the right."""
    raise NotImplementedError("your turn")


def to_adjust(arrows, treatment, result):
    """arrows: [(cause, effect)], without cycles. Sorted list of the common causes."""

    raise NotImplementedError("your turn")


def uplift_profit(with_it, without_it, real_effect, cost):
    """with_it, without_it: two predictions for each person. (share of people who get it, total real gain minus the cost)."""
    raise NotImplementedError("your turn")
