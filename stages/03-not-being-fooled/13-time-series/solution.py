"""Intervals that keep their promise: reference solution"""
import numpy as np


def mase(actual, forecast, history, season):
    """Mean absolute error divided by the in-sample error of the seasonal naive forecast on `history`
    (|history[t] - history[t - season]|). Below 1 is better than repeating the last season."""
    actual, forecast, history = (np.asarray(v, float) for v in (actual, forecast, history))
    scale = np.abs(history[season:] - history[:-season]).mean()
    return float(np.abs(actual - forecast).mean() / scale)


def pinball(actual, forecast, q):
    """Mean quantile loss: q * error when the forecast is too low, (1 - q) * |error| when too high."""
    e = np.asarray(actual, float) - np.asarray(forecast, float)
    return float(np.maximum(q * e, (q - 1) * e).mean())


def conformal(calibration_errors, forecast, coverage):
    """Interval (low, high) around each forecast. The half-width is the ceil((n + 1) * coverage)-th smallest
    absolute calibration error, infinite if that position exceeds n."""
    e = np.sort(np.abs(calibration_errors))
    position = int(np.ceil((len(e) + 1) * coverage - 1e-9))
    half = e[position - 1] if position <= len(e) else np.inf
    forecast = np.asarray(forecast, float)
    return forecast - half, forecast + half
