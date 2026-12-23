"""Metrics that answer the right question

Precision, recall, ROC and PR: choose the number before the model.
https://futureintelligence.space/academy/paths/ml-engineer/classification-metrics
"""
import numpy as np
rng = np.random.default_rng(0)

def roc_auc(y, s):                                       # via ranks: P(score_pos > score_neg)
    r = np.empty(len(s)); r[s.argsort()] = np.arange(1, len(s) + 1)
    p = y.sum(); n = len(y) - p
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)

def average_precision(y, s):
    y = y[s.argsort()[::-1]]
    precision = y.cumsum() / np.arange(1, len(y) + 1)
    return precision[y == 1].mean()                      # mean precision at each hit

def at_threshold(y, s, t):
    f = s >= t; tp = (f & (y == 1)).sum()
    return tp / max(f.sum(), 1), tp / y.sum()

def population(n, rate):
    y = (rng.random(n) < rate).astype(int)
    return y, rng.normal(size=n) + 2 * y                 # same separation whatever the rate

for rate in (0.5, 0.01):
    y, s = population(100_000, rate)
    p, r = at_threshold(y, s, 1.0)
    print(f"positives {rate:4.0%}: ROC AUC {roc_auc(y, s):.3f}  AP {average_precision(y, s):.3f}  "
          f"precision {p:.2f}  recall {r:.2f}  accuracy of 'always no' {1 - y.mean():.1%}")

y, s = population(50_000, 0.01)                          # guardrail: a subgroup hidden by the average
group = rng.random(50_000) < 0.1
s[group & (y == 1)] -= 2                                 # the model is blind on this 10%
print("recall overall %.2f, on the small group %.2f" % (at_threshold(y, s, 1.0)[1], at_threshold(y[group], s[group], 1.0)[1]))
