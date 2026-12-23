from helpers import load

ex = load(__file__)

import pytest

nan = float("nan")


@pytest.mark.parametrize("a, b, cause", [
    (1.0, 1.0 + 1e-9, None), (None, nan, None), (None, 0.0, "missing"), (nan, 3, "missing"),
    (12.0, 1200.0, "scale"), (7200, 2, "scale"), (0.123456, 0.12346, "rounding"), (5, 9, "value"), (0, 5, "value"), (1e9, 1e9 + 1, None),
])
def test_causes(a, b, cause):
    assert ex.difference(a, b) == cause


def test_report():
    offline = {0: {"age": 30, "spend": 1.5, "city": 1}, 1: {"age": None, "spend": 2.5}, 2: {"age": 40, "spend": 3.0}, 9: {"age": 1}}
    online = {0: {"age": 30, "spend": 150}, 1: {"age": 0, "spend": 250}, 2: {"age": 40, "spend": 3.0}}
    assert ex.parity_report(offline, online) == {
        "age": {"compared": 3, "different": 1, "cause": "missing", "example": 1},
        "spend": {"compared": 3, "different": 2, "cause": "scale", "example": 0},
    }
    assert ex.parity_report({}, {}) == {}
