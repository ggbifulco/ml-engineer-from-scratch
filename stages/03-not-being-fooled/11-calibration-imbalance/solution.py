"""Two repairs without retraining: reference solution"""
import numpy as np


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def fit_temperature(logits, y, low=0.05, high=20.0, steps=80):
    """T > 0 minimising log_loss(y, sigmoid(logits / T)), by golden-section search on log T
    (the loss has a single valley)."""
    loss = lambda lt: log_loss(y, sigmoid(logits / np.exp(lt)))
    a, b, ratio = np.log(low), np.log(high), (5 ** 0.5 - 1) / 2
    for _ in range(steps):
        c, d = b - ratio * (b - a), a + ratio * (b - a)
        if loss(c) < loss(d):
            b = d
        else:
            a = c
    return float(np.exp((a + b) / 2))


def correct_prior(p, train_rate, real_rate):
    """Probabilities learnt with a share train_rate of positives, corrected for a world with real_rate.

    Multiply the odds p / (1 - p) by [real/(1-real)] / [train/(1-train)]. Must handle p = 0 and p = 1.
    """
    p = np.asarray(p, float)
    factor = real_rate / (1 - real_rate) * (1 - train_rate) / train_rate
    return p * factor / (p * factor + 1 - p)
