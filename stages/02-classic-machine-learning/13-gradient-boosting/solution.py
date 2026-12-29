"""The best question, even with missing data: reference solution"""
import numpy as np


def leaf_value(g, h, lam):
    """Best constant for a leaf: -G / (H + lam)"""
    return -g.sum() / (h.sum() + lam)


def best_split(x, g, h, lam=1.0, min_child=1):
    """Best split of one feature x (it may contain NaN). g, h: gradient and Hessian of each row.

    gain = 1/2 [G_L²/(H_L+lam) + G_R²/(H_R+lam) - G²/(H+lam)]
    Candidate thresholds are midpoints between consecutive distinct values; x < threshold goes left.
    For each one try all the missing values left, then right. Each side needs at least min_child rows.
    Return {"gain", "threshold", "missing": "left" | "right"} or None if no split has positive gain.
    On equal gains keep the first one found (lower threshold, then missing left).
    """
    score = lambda G, H: G * G / (H + lam)
    miss = np.isnan(x)
    Gm, Hm, nm = g[miss].sum(), h[miss].sum(), int(miss.sum())
    G, H, n = g.sum(), h.sum(), len(x)
    order = np.argsort(x[~miss], kind="stable")
    xs, gs, hs = x[~miss][order], g[~miss][order].cumsum(), h[~miss][order].cumsum()
    best = None
    for i in range(len(xs) - 1):
        if xs[i] == xs[i + 1]:
            continue
        for side in ("left", "right"):
            to_left = side == "left"
            GL, HL, nl = gs[i] + to_left * Gm, hs[i] + to_left * Hm, i + 1 + to_left * nm
            if nl < min_child or n - nl < min_child:
                continue
            gain = (score(GL, HL) + score(G - GL, H - HL) - score(G, H)) / 2
            if gain > 1e-12 and (best is None or gain > best["gain"] + 1e-12):
                best = {"gain": float(gain), "threshold": float((xs[i] + xs[i + 1]) / 2), "missing": side}
    return best
