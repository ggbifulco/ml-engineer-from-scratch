"""Rare classes and honest probabilities

Weights, sampling and calibration: when 0.8 really means 80%.
https://futureintelligence.space/academy/paths/ml-engineer/calibration-imbalance
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def make(n):
    X = rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(X @ [1.5, -1, .5, 0] - 4)))
    return X, (rng.random(n) < p).astype(int)

def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])      # equal-count bins
    b = np.digitize(p, edges)
    return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())

Xtr, ytr = make(20000); Xcal, ycal = make(5000); Xte, yte = make(20000)
pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
bal = np.concatenate([neg, rng.choice(pos, len(neg))])             # oversample to 50/50

plain = LogisticRegression().fit(Xtr, ytr)
over = LogisticRegression().fit(Xtr[bal], ytr[bal])
platt = LogisticRegression(C=1e6).fit(over.decision_function(Xcal)[:, None], ycal)   # fresh data!

preds = {"as is": plain.predict_proba(Xte)[:, 1],
         "oversampled": over.predict_proba(Xte)[:, 1],
         "oversampled + Platt": platt.predict_proba(over.decision_function(Xte)[:, None])[:, 1]}
print(f"true rate {yte.mean():.1%}")
for name, p in preds.items():
    print(f"{name:20s} mean prediction {p.mean():5.1%}  AUC {roc_auc_score(yte, p):.3f}  "
          f"ECE {ece(yte, p):.3f}  Brier {((p - yte) ** 2).mean():.3f}")
