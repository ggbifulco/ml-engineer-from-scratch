"""Two repairs without retraining

Instructions in README.md. Check your work with: python learn.py check 11
"""
import numpy as np


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def fit_temperature(logits, y, low=0.05, high=20.0, steps=80):
    """T > 0 minimising log_loss(y, sigmoid(logits / T)), by golden-section search on log T
    (the loss has a single valley)."""
    raise NotImplementedError("your turn")


def correct_prior(p, train_rate, real_rate):
    """Probabilities learnt with a share train_rate of positives, corrected for a world with real_rate.

    Multiply the odds p / (1 - p) by [real/(1-real)] / [train/(1-train)]. Must handle p = 0 and p = 1.
    """
    raise NotImplementedError("your turn")
