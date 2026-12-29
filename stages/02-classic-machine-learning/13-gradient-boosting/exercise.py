"""The best question, even with missing data

Instructions in README.md. Check your work with: python learn.py check 13
"""
import numpy as np


def leaf_value(g, h, lam):
    """Best constant for a leaf: -G / (H + lam)"""
    raise NotImplementedError("your turn")


def best_split(x, g, h, lam=1.0, min_child=1):
    """Best split of one feature x (it may contain NaN). g, h: gradient and Hessian of each row.

    gain = 1/2 [G_L²/(H_L+lam) + G_R²/(H_R+lam) - G²/(H+lam)]
    Candidate thresholds are midpoints between consecutive distinct values; x < threshold goes left.
    For each one try all the missing values left, then right. Each side needs at least min_child rows.
    Return {"gain", "threshold", "missing": "left" | "right"} or None if no split has positive gain.
    On equal gains keep the first one found (lower threshold, then missing left).
    """
    raise NotImplementedError("your turn")
