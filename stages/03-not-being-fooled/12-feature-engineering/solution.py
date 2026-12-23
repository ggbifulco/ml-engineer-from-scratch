"""Features as they were known at the time: reference solution"""
import pandas as pd


def point_in_time(events, features, key, max_age=None):
    """events: columns key, "time". features: columns key, "known_at", and some values.

    Return events in their original order and index, plus the value columns of the latest feature row of the
    same key with known_at <= time (missing if there is none, or if it is older than max_age).
    """
    left = events.reset_index(names="_row").sort_values("time", kind="stable")
    right = features.sort_values("known_at", kind="stable")
    tolerance = pd.Timedelta(max_age) if max_age is not None else None
    out = pd.merge_asof(left, right, left_on="time", right_on="known_at", by=key, tolerance=tolerance)
    out = out.drop(columns="known_at").set_index("_row").reindex(events.index)
    out.index.name = events.index.name
    return out


def trailing_sum(events, key, value, window):
    """For each event, the sum of `value` over the same key in [time - window, time), current event and
    simultaneous ones excluded. 0 when there are none. Returns a Series aligned with events."""
    window, out = pd.Timedelta(window), pd.Series(0.0, index=events.index)
    for _, group in events.groupby(key):
        for i, t in group["time"].items():
            past = (group["time"] < t) & (group["time"] >= t - window)
            out[i] = group.loc[past, value].sum()
    return out
