"""Splitting data and stopping leakage

Why a model that is perfect in the lab fails on day one.
https://futureintelligence.space/academy/paths/ml-engineer/data-splits-leakage
"""
import numpy as np
rng = np.random.default_rng(0)

def knn_acc(Xtr, ytr, Xte, yte):
    d = ((Xte[:, None] - Xtr[None]) ** 2).sum(-1)
    return (ytr[d.argmin(1)] == yte).mean()

# Leak 1: several rows per patient, random split
patients = np.repeat(np.arange(60), 10)
style = rng.normal(size=(60, 20))                       # each patient has a recognisable "style"
X = style[patients] + 0.3 * rng.normal(size=(600, 20))
y = rng.integers(0, 2, 60)[patients]                    # diagnosis: a coin flip per patient
rows = rng.permutation(600)
by_row = knn_acc(X[rows[:450]], y[rows[:450]], X[rows[450:]], y[rows[450:]])
accs = []
for _ in range(20):
    test_p = rng.choice(60, 15, replace=False); m = np.isin(patients, test_p)
    accs.append(knn_acc(X[~m], y[~m], X[m], y[m]))
print(f"split by row     {by_row:.0%}   <- recognises the patient")
print(f"split by patient {np.mean(accs):.0%}   <- the truth")

# Leak 2: choosing features on ALL the data before cross-validation
def top(X, y, k=20):                                    # features most correlated with the label
    return np.abs((X - X.mean(0)).T @ (y - y.mean())).argsort()[-k:]
def cv(select_inside):
    X, y = rng.normal(size=(80, 5000)), rng.integers(0, 2, 80)
    folds, accs, all_f = np.array_split(rng.permutation(80), 8), [], top(X, y)
    for f in folds:
        tr = np.setdiff1d(np.arange(80), f)
        cols = top(X[tr], y[tr]) if select_inside else all_f
        accs.append(knn_acc(X[np.ix_(tr, cols)], y[tr], X[np.ix_(f, cols)], y[f]))
    return np.mean(accs)
outside, inside = (np.mean([cv(s) for _ in range(20)]) for s in (False, True))
print(f"features chosen outside the folds {outside:.0%}   inside {inside:.0%}")
