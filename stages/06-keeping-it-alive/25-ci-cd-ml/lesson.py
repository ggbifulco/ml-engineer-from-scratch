"""CI/CD for machine learning

Testing code, data and model, and releasing with a safe way back.
https://futureintelligence.space/academy/paths/ml-engineer/ci-cd-ml
"""
import time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def data(n):
    d = pd.DataFrame({"debt": rng.uniform(0, 1, n), "income": rng.normal(0, 1, n), "postcode": rng.integers(0, 50, n)})
    bias = (d["postcode"] < 5) * 1.5                          # historical decisions punished some areas
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-(3 * d["debt"] - d["income"] - 2 + bias)))).astype(int)
    return d

train, test = data(12000), data(6000)
current = HistGradientBoostingClassifier(max_iter=15, monotonic_cst={"debt": 1}, random_state=0).fit(train[["debt", "income"]], train["y"])
candidate = HistGradientBoostingClassifier(max_iter=80, random_state=0).fit(train[["debt", "income", "postcode"]], train["y"])
predict = {"current": lambda d: current.predict_proba(d[["debt", "income"]])[:, 1],
           "candidate": lambda d: candidate.predict_proba(d[["debt", "income", "postcode"]])[:, 1]}

def gate(new, old, d):
    checks = {}
    a, b = roc_auc_score(d["y"], new(d)), roc_auc_score(d["y"], old(d))
    checks[f"metric not worse ({a:.3f} vs {b:.3f})"] = a >= b - 0.002
    moved = d.assign(postcode=rng.permutation(d["postcode"]))
    gap = np.abs(new(moved) - new(d)).max()
    checks[f"invariant to postcode (max change {gap:.2f})"] = gap < 0.02
    more = d.assign(debt=np.clip(d["debt"] + 0.3, 0, 1))
    wrong = (new(more) < new(d) - 0.01).mean()
    checks[f"more debt never lowers risk ({wrong:.1%} violations)"] = wrong < 0.01
    easy = pd.DataFrame({"debt": [0.0, 1.0], "income": [2.0, -2.0], "postcode": [20, 20]})
    checks["obvious cases"] = bool(new(easy)[0] < 0.3 and new(easy)[1] > 0.7)
    t = time.perf_counter(); new(d); ms = (time.perf_counter() - t) * 1000 / len(d)
    checks["fast enough"] = ms < 1
    return checks

for name in ("current", "candidate"):
    result = gate(predict[name], predict["current"], test)
    print(f"\n{name}: {'RELEASE' if all(result.values()) else 'BLOCKED'}")
    for c, ok in result.items(): print("  ", "PASS" if ok else "FAIL", c)
