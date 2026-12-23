from helpers import load

ex = load(__file__)

import pandas as pd

ts = pd.Timestamp
EVENTS = pd.DataFrame({"user": ["a", "b", "a", "a"], "time": [ts("2026-03-10"), ts("2026-03-05"), ts("2026-03-01"), ts("2026-03-20")], "amount": [10, 7, 1, 5]}, index=[7, 3, 9, 1])
FEATURES = pd.DataFrame({"user": ["a", "a", "b"], "known_at": [ts("2026-03-15"), ts("2026-03-02"), ts("2026-03-05")], "score": [0.9, 0.2, 0.5]})


def test_only_what_was_known():
    out = ex.point_in_time(EVENTS, FEATURES, "user")
    assert out.index.tolist() == [7, 3, 9, 1]
    assert out["score"].fillna(-1).tolist() == [0.2, 0.5, -1, 0.9]
    assert list(out.columns) == ["user", "time", "amount", "score"]


def test_stale_values_are_dropped():
    out = ex.point_in_time(EVENTS, FEATURES, "user", max_age="7D")
    assert out["score"].fillna(-1).tolist() == [-1, 0.5, -1, 0.9]


def test_trailing_sum_excludes_the_present():
    out = ex.trailing_sum(EVENTS, "user", "amount", "10D")
    assert out.to_dict() == {7: 1, 3: 0, 9: 0, 1: 10}


def test_simultaneous_events_do_not_see_each_other():
    e = pd.DataFrame({"user": ["a", "a"], "time": [ts("2026-01-01")] * 2, "amount": [3, 4]})
    assert ex.trailing_sum(e, "user", "amount", "1D").tolist() == [0, 0]
