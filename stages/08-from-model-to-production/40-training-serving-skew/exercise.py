"""Offline and online differences, with the cause

Instructions in README.md. Check your work with: python learn.py check 40
"""
import math


def missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def difference(offline, online, tol=1e-6):
    """Compare two values (numbers, None or NaN). Return None if they agree, otherwise one of
    - "missing": exactly one of them is missing (None and NaN count as equal to each other)
    - "scale": online is offline times 10, 100, 1000, 60, 3600 or the inverse (relative tolerance 1e-6)
    - "rounding": the relative difference is below 1%
    - "value": anything else
    Agreement: |a - b| <= tol * max(1, |a|, |b|).
    """
    raise NotImplementedError("your turn")


def parity_report(offline, online):
    """offline, online: dict row id -> dict feature -> value. Compare the ids and features present in both.

    Return dict feature -> {"compared": n, "different": n, "cause": most common cause or None,
    "example": id of the first differing row, in offline order, or None}.
    """
    raise NotImplementedError("your turn")
