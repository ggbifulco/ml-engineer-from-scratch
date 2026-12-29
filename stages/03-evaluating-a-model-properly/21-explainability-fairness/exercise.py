"""A reason for every decision

Instructions in README.md. Check your work with: python learn.py check 21
"""
import numpy as np


def sampled_shapley(model, person, background, orders, rng):
    """Shapley values estimated on a few random orders. Return (start, values).

    model: function from a table (rows, features) to one prediction per row. person: 1-D array.
    background: table of typical rows. `start` is the average prediction on the background.
    For each of the `orders` random orders, begin with the background and copy the person's features
    into all its rows, one at a time: the change of the average prediction goes to that feature.
    Average over the orders. The model must be called at most once per step."""
    raise NotImplementedError("your turn")


def group_report(repaid, approved, group, smallest=30):
    """For each group a dict with:

    approved      share of approved                                   (demographic parity)
    good_approved share of approved among those who repay             (equal opportunity)
    approved_good share of those who repay among the approved         (predictive parity)

    A share computed on fewer than `smallest` people is None: too few to say anything."""
    raise NotImplementedError("your turn")


def smallest_change(model, person, moves, limit):
    """The cheapest change that takes the prediction to `limit` or above.

    `moves` is a list of (feature index, new value, cost). You may use one move or two on different
    features; the cost of two is their sum. Return the list of moves used, [] if the person is already
    above the limit, None if nothing is enough. With equal cost, a single move wins."""
    raise NotImplementedError("your turn")
