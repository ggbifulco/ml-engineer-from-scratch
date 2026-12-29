from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
X = rng.normal(size=(30, 4))
y = 5 + X @ [2, -1, 0, 0.5] + rng.normal(0, 0.5, 30)


def test_recovers_an_exact_line():
    assert np.allclose(ex.fit(X, 3 + X @ [1, 2, 3, 4], 0), [3, 1, 2, 3, 4])


def test_the_intercept_is_not_shrunk():
    w = ex.fit(X, y + 100, 1e9)
    assert np.abs(w[1:]).max() < 1e-3
    assert w[0] == pytest.approx((y + 100).mean(), abs=1e-3)


@pytest.mark.parametrize("ridge", [0.0, 1.0, 20.0])
def test_shortcut_equals_really_leaving_one_out(ridge):
    slow = []
    for i in range(len(X)):
        keep = np.arange(len(X)) != i
        w = ex.fit(X[keep], y[keep], ridge)
        slow.append(y[i] - (w[0] + X[i] @ w[1:]))
    assert np.allclose(ex.loo_errors(X, y, ridge), slow)


def test_noise_features_ask_for_more_ridge():
    Xn = rng.normal(size=(25, 20))
    grid = [1e-3, 0.1, 1, 10, 100, 1000]
    assert ex.choose_ridge(Xn, rng.normal(size=25), grid) >= 10
    assert ex.choose_ridge(X, 3 + X @ [1, 2, 3, 4], grid) == 1e-3
