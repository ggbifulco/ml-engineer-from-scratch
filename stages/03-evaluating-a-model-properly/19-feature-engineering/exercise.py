"""Features that do not look at the future

Instructions in README.md. Check your work with: python learn.py check 19
"""
import pandas as pd


def point_in_time(events, features, key, max_age=None):
    """events: columns key, "time". features: columns key, "known_at", and some values.

    Return events in their original order and index, plus the value columns of the latest feature row of the
    same key with known_at <= time (missing if there is none, or if it is older than max_age).
    """
    raise NotImplementedError("your turn")


def trailing_sum(events, key, value, window):
    """For each event, the sum of `value` over the same key in [time - window, time), current event and
    simultaneous ones excluded. 0 when there are none. Returns a Series aligned with events."""
    raise NotImplementedError("your turn")
