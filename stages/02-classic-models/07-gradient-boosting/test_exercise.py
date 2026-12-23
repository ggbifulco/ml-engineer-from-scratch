from helpers import load

ex = load(__file__)

import numpy as np
import pytest

nan = np.nan


def squared(y):
    """Gradients of the squared error starting from a prediction of zero"""
    return -np.asarray(y, float), np.ones(len(y))


def test_leaf_is_the_shrunken_mean():
    g, h = squared([2, 4])
    assert ex.leaf_value(g, h, 0) == 3
    assert ex.leaf_value(g, h, 2) == 1.5


def test_obvious_split():
    s = ex.best_split(np.array([3.0, 1.0, 10.0, 12.0]), *squared([0, 0, 5, 5]), lam=0)
    assert s["threshold"] == 6.5
    assert s["gain"] == pytest.approx(0.5 * (50 - 25))


def test_missing_values_go_where_they_help():
    x = np.array([1, 2, 10, 11, nan, nan])
    assert ex.best_split(x, *squared([0, 0, 5, 5, 5, 5]))["missing"] == "right"
    assert ex.best_split(x, *squared([5, 5, 0, 0, 5, 5]))["missing"] == "left"


def test_no_useful_split():
    assert ex.best_split(np.array([1.0, 1.0, 1.0]), *squared([1, 2, 3])) is None
    assert ex.best_split(np.array([1.0, 2.0]), *squared([4, 4]), lam=0) is None


def test_min_child():
    x, (g, h) = np.arange(6.0), squared([9, 0, 0, 0, 0, 0])
    assert ex.best_split(x, g, h)["threshold"] == 0.5
    assert ex.best_split(x, g, h, min_child=2)["threshold"] == 1.5


def test_equal_values_are_never_separated():
    s = ex.best_split(np.array([1.0, 1.0, 2.0, 2.0]), *squared([0, 9, 9, 9]), lam=0)
    assert s["threshold"] == 1.5
