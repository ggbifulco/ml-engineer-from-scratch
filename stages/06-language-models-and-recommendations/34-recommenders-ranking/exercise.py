"""From scores to a good list

Instructions in README.md. Check your work with: python learn.py check 34
"""
import numpy as np


def recommend(person, films, bias, seen, k):
    """Indices of the k films with the highest score person @ film + bias, best first.
    Leave out the ones in `seen` (a list of indices). Return fewer than k if there are not enough."""
    raise NotImplementedError("your turn")


def ndcg(recommended, gains, k):
    """NDCG at k. `gains` maps a film to its value (stars, minutes...): films not in it are worth 0.
    The ideal list holds the best k gains, recommended or not. Return 0.0 if every gain is 0."""
    raise NotImplementedError("your turn")


def true_interest(log, looked_at):
    """Estimate how much each film interests people, without the effect of the position.

    `log` is a list of (film, position, clicked), one row each time a film was shown, positions from 0.
    `looked_at[position]` is the probability that the position is looked at. Weigh each click
    1 / looked_at[position] and divide by the times the film was shown. Return a dict."""
    raise NotImplementedError("your turn")


def with_variety(ranked, genre, k, most):
    """Go through `ranked` in order and pick k films with at most `most` of the same genre.
    If they are not enough, fill the empty places with the skipped ones, in order."""
    raise NotImplementedError("your turn")
