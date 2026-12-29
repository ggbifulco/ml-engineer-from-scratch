"""Rare classes and calibrated probabilities

If the model says 30%, does it really happen 30 times in 100? You learn to check it, to see why balancing the classes ruins the probabilities and to correct them in three ways.
https://futureintelligence.space/academy/paths/ml-engineer/calibration-imbalance
"""
import numpy as np

said = np.array([0.1] * 10 + [0.7] * 10)                   # what the forecaster said
rained = np.array([1] + [0] * 9 + [1] * 5 + [0] * 5)       # what happened
for p in (0.1, 0.7):
    days = said == p
    print(f"said {p:.0%}: it rained {rained[days].mean():.0%} of the times, over {days.sum()} days")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def loans(n):
    X = rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(X @ [1.5, -1, 0.5, 0] - 4)))
    return X, (rng.random(n) < p).astype(int)              # 1: the loan is not paid back

def reliability(y, p, bins=5):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])
    group = np.digitize(p, edges)                          # groups with the same number of loans
    parts = [group == g for g in range(bins) if (group == g).any()]
    return [(p[part].mean(), y[part].mean(), part.mean()) for part in parts]

def ece(y, p): return sum(share * abs(a - b) for a, b, share in reliability(y, p, 10))

Xtr, ytr = loans(20_000)
Xcal, ycal = loans(5_000)                                  # kept aside for the corrections
Xte, yte = loans(20_000)
print(f"loans not paid back: {ytr.mean():.1%}")
plain = LogisticRegression().fit(Xtr, ytr)
p_plain = plain.predict_proba(Xte)[:, 1]
for a, b, _ in reliability(yte, p_plain):
    print(f"predicted {a:6.1%}   observed {b:6.1%}")
print(f"ECE {ece(yte, p_plain):.4f}")

bad, good = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
rows = np.concatenate([good, rng.choice(bad, len(good))])  # copy the bad ones until they are half
over = LogisticRegression().fit(Xtr[rows], ytr[rows])
p_over = over.predict_proba(Xte)[:, 1]

def report(name, p):
    print(f"{name:18s} average {p.mean():5.1%}  AUC {roc_auc_score(yte, p):.3f}  "
          f"ECE {ece(yte, p):.3f}  Brier {((p - yte) ** 2).mean():.3f}")

print(f"truth: {yte.mean():.1%}")
report("as they are", p_plain)
report("half and half", p_over)

def back_to_reality(p, train_share, real_share):
    odds = p / (1 - p)
    odds *= (real_share / (1 - real_share)) / (train_share / (1 - train_share))
    return odds / (1 + odds)

report("corrected prior", back_to_reality(p_over, 0.5, ytr.mean()))

z = over.decision_function(Xcal)[:, None]                  # the scores before the sigmoid
platt = LogisticRegression(C=1e6).fit(z, ycal)             # two numbers: a slope and a shift
print(f"slope {platt.coef_[0, 0]:.2f}, shift {platt.intercept_[0]:.2f}")
report("Platt scaling", platt.predict_proba(over.decision_function(Xte)[:, None])[:, 1])

def isotonic(score, y):
    order = score.argsort()
    blocks = []                                            # [sum, how many] of neighbours together
    for v in y[order]:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()                    # it went down: merge the last two blocks
            blocks[-1][0] += total
            blocks[-1][1] += count
    steps = np.concatenate([[t / c] * c for t, c in blocks])
    return lambda new: np.interp(new, score[order], steps)

for n in (100, 1000, 5000):
    f = isotonic(z[:n, 0], ycal[:n])
    report(f"isotonic, {n}", np.clip(f(over.decision_function(Xte)), 0, 1))

amounts = rng.lognormal(9, 0.6, len(yte))                  # size of each loan, in euros
lost = (amounts * yte).sum() / 1e6
for name, p in {"as they are": p_plain, "half and half": p_over}.items():
    print(f"{name:14s} expected losses {(amounts * p).sum() / 1e6:6.1f} million, real {lost:.1f}")

for n in (100, 1000, 10_000):                              # a perfect model, measured on n cases
    e = []
    for _ in range(200):
        p = rng.uniform(0, 0.2, n)
        e.append(ece((rng.random(n) < p).astype(int), p))
    print(f"perfect model on {n:5d} cases: ECE {np.mean(e):.3f}")
