"""Offline and online differences, with the cause: reference solution"""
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
    if missing(offline) or missing(online):
        return None if missing(offline) and missing(online) else "missing"
    size = max(abs(offline), abs(online))
    if abs(offline - online) <= tol * max(1, size):
        return None
    for f in (10, 100, 1000, 60, 3600):
        if any(math.isclose(online, offline * k, rel_tol=1e-6) for k in (f, 1 / f)):
            return "scale"
    return "rounding" if abs(offline - online) < 0.01 * size else "value"


def parity_report(offline, online):
    """offline, online: dict row id -> dict feature -> value. Compare the ids and features present in both.

    Return dict feature -> {"compared": n, "different": n, "cause": most common cause or None,
    "example": id of the first differing row, in offline order, or None}.
    """
    report = {}
    for row, features in offline.items():
        for name, value in features.items():
            if name not in online.get(row, {}):
                continue
            r = report.setdefault(name, {"compared": 0, "causes": [], "example": None})
            r["compared"] += 1
            cause = difference(value, online[row][name])
            if cause:
                r["example"] = row if r["example"] is None else r["example"]
                r["causes"].append(cause)
    return {name: {"compared": r["compared"], "different": len(r["causes"]),
                   "cause": max(r["causes"], key=r["causes"].count) if r["causes"] else None,
                   "example": r["example"]} for name, r in report.items()}
