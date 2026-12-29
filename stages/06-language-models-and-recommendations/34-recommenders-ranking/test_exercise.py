from helpers import load

ex = load(__file__)

import numpy as np
import pytest


def test_recommend_skips_what_was_seen():
    films, bias = [[1, 0], [0, 1], [1, 1], [-1, 0]], [0, .5, 0, 0]
    assert list(ex.recommend([2, 1], films, bias, [], 2)) == [2, 0]
    assert list(ex.recommend([2, 1], films, bias, [2], 2)) == [0, 1]
    assert list(ex.recommend([2, 1], films, bias, [0, 1, 2], 3)) == [3]


def test_ndcg_by_hand():
    assert ex.ndcg([5, 7, 9], {7: 1}, 3) == pytest.approx(1 / np.log2(3))
    assert ex.ndcg([7, 8], {7: 1, 8: 1, 9: 1}, 2) == pytest.approx(1)
    assert ex.ndcg([1, 2, 7], {7: 1}, 2) == 0


def test_ndcg_with_stars():
    gains = {1: 5, 2: 3}
    want = (3 + 5 / np.log2(3)) / (5 + 3 / np.log2(3))
    assert ex.ndcg([2, 1], gains, 10) == pytest.approx(want)
    assert ex.ndcg([1, 2], {}, 10) == 0
    assert ex.ndcg([1, 2], {1: 0}, 10) == 0


def test_interest_without_the_position():
    r, looked = np.random.default_rng(0), [1, .5, .25]
    interest, log = {"a": .1, "b": .2, "c": .4}, []
    for place, film in enumerate("abc"):
        log += [(film, place, int(c)) for c in r.random(60_000) < looked[place] * interest[film]]
    got = ex.true_interest(log, looked)
    assert got == pytest.approx(interest, abs=.02)


def test_the_same_film_in_two_positions():
    log = [("a", 0, 1), ("a", 0, 0), ("a", 1, 1), ("a", 1, 0)]
    assert ex.true_interest(log, [1, .5]) == {"a": pytest.approx(.75)}


def test_variety():
    genre = {1: "x", 2: "x", 3: "x", 4: "y", 5: "x", 6: "z"}
    assert ex.with_variety([1, 2, 3, 4, 5, 6], genre, 4, 2) == [1, 2, 4, 6]
    assert ex.with_variety([1, 2, 3, 5], genre, 3, 1) == [1, 2, 3]
    assert ex.with_variety([1, 2], genre, 5, 1) == [1, 2]
