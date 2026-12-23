"""Intervals that keep their promise

Instructions in README.md. Check your work with: python learn.py check 13
"""
import numpy as np


def mase(actual, forecast, history, season):
    """Mean absolute error divided by the in-sample error of the seasonal naive forecast on `history`
    (|history[t] - history[t - season]|). Below 1 is better than repeating the last season."""
    raise NotImplementedError("your turn")


def pinball(actual, forecast, q):
    """Mean quantile loss: q * error when the forecast is too low, (1 - q) * |error| when too high."""
    raise NotImplementedError("your turn")


def conformal(calibration_errors, forecast, coverage):
    """Interval (low, high) around each forecast. The half-width is the ceil((n + 1) * coverage)-th smallest
    absolute calibration error, infinite if that position exceeds n."""
    raise NotImplementedError("your turn")
