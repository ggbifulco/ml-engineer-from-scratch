"""Logistic regression and decision thresholds

From probability to action: the threshold is a cost decision, not 0.5.
https://futureintelligence.space/academy/paths/ml-engineer/logistic-regression
"""
import numpy as np
rng = np.random.default_rng(0)

def make(n):
    X = np.c_[rng.normal(size=n), rng.normal(size=n), rng.integers(0, 2, n)]  # amount, hour, new device
    logit = -3.5 + 1.2 * X[:, 0] + 0.1 * X[:, 1] + 1.8 * X[:, 2]
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)

sigmoid = lambda z: 1 / (1 + np.exp(-z))

def train(X, y, lr=0.5, steps=2000, l2=1e-3):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        g = sigmoid(X @ w + b) - y                 # the whole gradient of cross-entropy
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b

Xtr, ytr = make(8000); Xva, yva = make(4000); Xte, yte = make(4000)
w, b = train(Xtr, ytr)
print("odds multipliers:", np.exp(w).round(2), "(amount, hour, new device)")

COST_FP, COST_FN = 5, 100                          # annoyed customer vs. unpaid fraud
def cost(p, y, t):
    act = p >= t
    return (act & (y == 0)).sum() * COST_FP + (~act & (y == 1)).sum() * COST_FN

pva, pte = sigmoid(Xva @ w + b), sigmoid(Xte @ w + b)
grid = np.linspace(0.01, 0.9, 90)
best = grid[np.argmin([cost(pva, yva, t) for t in grid])]    # chosen on validation
print(f"theory {COST_FP / (COST_FP + COST_FN):.3f}, best on validation {best:.3f}")
for t in (0.5, best):
    print(f"threshold {t:.2f}: accuracy {((pte >= t) == yte).mean():.1%}, cost on test {cost(pte, yte, t)}")
