from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_the_same_number_for_each_class():
    P = [[.9, .1], [.95, .05], [.8, .2], [.4, .6], [.45, .55]]
    assert ex.balanced_pseudo_labels(P, 1) == {1: 0, 3: 1}
    assert ex.balanced_pseudo_labels(P, 2) == {1: 0, 0: 0, 3: 1, 4: 1}


def test_a_class_without_predictions():
    assert ex.balanced_pseudo_labels([[.5, .3, .2], [.6, .1, .3]], 5) == {0: 0, 1: 0}


def chain(groups):
    n = sum(groups)
    A, start = np.zeros((n, n)), 0
    for g in groups:
        for i in range(start, start + g - 1):
            A[i, i + 1] = A[i + 1, i] = 1
        start += g
    return A / A.sum(1, keepdims=True)


def test_labels_walk_along_the_chain():
    S = chain([6, 4])
    assert list(ex.spread(S, {0: 2, 9: 1}, 3)) == [2] * 6 + [1] * 4


def test_the_nearest_label_wins():
    got = list(ex.spread(chain([9]), {0: 0, 8: 1}, 2, alpha=.9, steps=200))
    assert got[:4] == [0] * 4 and got[5:] == [1] * 4


def test_uncertain():
    P = [[.5, .5, 0], [.9, .1, 0], [.4, .3, .3], [.34, .33, .33]]
    assert list(ex.most_uncertain(P, 2, [])) == [0, 3]
    assert list(ex.most_uncertain(P, 2, [0])) == [3, 2]


def test_one_good_rule_beats_two_poor_ones():
    p = ex.weighted_vote([[1, -1, -1], [0, 1, 0], [0, 0, 0]], [.95, .6, .6])
    assert p[0] == pytest.approx(19 / (19 + 1.5 ** 2)) and p[1] == pytest.approx(.6)
    assert p[2] == pytest.approx(.5)


def test_the_prior_counts():
    assert ex.weighted_vote([[0], [1]], [.8], prior=.2) == pytest.approx([.2, .5])
