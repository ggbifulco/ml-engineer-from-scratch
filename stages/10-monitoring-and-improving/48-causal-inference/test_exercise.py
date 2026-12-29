from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(1)


def coupons(n=20000):
    loyal = rng.random(n) < 0.4
    p = np.where(loyal, 0.7, 0.2)
    t = rng.random(n) < p
    return loyal, p, t, 30 + 25 * loyal + 4 * t + rng.normal(0, 5, n)


def test_adjust():
    loyal, _, t, y = coupons()
    assert y[t].mean() - y[~t].mean() > 12
    effect, out = ex.adjust(y, t, loyal)
    assert effect == pytest.approx(4, abs=0.3) and out == 0
    y, t, g = np.array([5.0, 1, 9, 9]), np.array([True, False, True, True]), np.array([0, 0, 1, 1])
    assert ex.adjust(y, t, g) == (4, 0.5)


def test_ipw():
    _, p, t, y = coupons()
    assert ex.ipw(y, t, p) == pytest.approx(4, abs=0.4)
    y, t = np.array([100.0, 1, 1, 0]), np.array([True, True, True, False])
    assert ex.ipw(y, t, np.array([1e-9, 0.5, 0.5, 0.5]), clip=0.5) == pytest.approx(34)  # no weight can explode


def test_did():
    assert ex.did([100, 102], [120, 122], [80, 82], [93, 95]) == pytest.approx(7)


def test_rdd():
    x = rng.uniform(0, 100, 20000)
    y = 2 + 0.05 * x + 1.5 * (x >= 60) + rng.normal(0, 0.5, 20000)
    assert ex.rdd(x, y, 60, 15) == pytest.approx(1.5, abs=0.12)
    assert ex.rdd(x, y, 30, 15) == pytest.approx(0, abs=0.12)


def test_to_adjust():
    a = [("loyal", "coupon"), ("loyal", "spend"), ("coupon", "visits"), ("spend", "visits"), ("coupon", "spend")]
    assert ex.to_adjust(a, "coupon", "spend") == ["loyal"]
    b = [("city", "income"), ("income", "spend"), ("city", "coupon"), ("lottery", "coupon"), ("coupon", "app"), ("app", "spend")]
    assert ex.to_adjust(b, "coupon", "spend") == ["city"]  # the lottery moves only the coupon, the app is in between


def test_uplift_profit():
    share, gain = ex.uplift_profit(np.array([10.0, 50, 12]), np.array([4.0, 49, 9]), np.array([5.0, 0, 4]), 2)
    assert share == pytest.approx(2 / 3) and gain == pytest.approx(5)
