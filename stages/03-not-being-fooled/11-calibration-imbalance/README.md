[ML Engineer from scratch](../../../README.md) / [Not being fooled](../README.md)

# Rare classes and honest probabilities

Weights, sampling and calibration: when 0.8 really means 80%.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/11-calibration-imbalance/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/calibration-imbalance)

## Why you need it

If a bank multiplies default probability by loan amount, a model that ranks well but says 30% instead of 10% triples the reserves. Ranking is enough to decide whom to call first. To compute an expected value you need probabilities that tell the truth.

## How it works

A model is **calibrated** if, among all cases it scores 0.8, about 80% are truly positive. You check with a *reliability diagram*: predictions in bins, mean prediction against observed frequency. **ECE** summarises the average gap, the **Brier score** measures calibration and discrimination together.

With rare classes the cleanest move is: train on the data as it is, shift the threshold. Weights and resampling can help models that ignore the minority class, but they distort probabilities, which then need correcting:

- **Platt / temperature scaling**: a sigmoid with one or two parameters. Little data, very stable.
- **Isotonic**: a step function. More flexible, needs thousands of examples.

## Build it

We artificially balance a 5% problem, watch the probabilities inflate, then repair them.

```python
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
```

AUC is the same in all three: oversampling added nothing and broke the probabilities.

Run it: `python learn.py run 11`. On a laptop CPU it prints (times will differ):

```text
true rate 6.1%
as is                mean prediction  6.2%  AUC 0.880  ECE 0.003  Brier 0.045
oversampled          mean prediction 31.6%  AUC 0.880  ECE 0.255  Brier 0.147
oversampled + Platt  mean prediction  6.2%  AUC 0.880  ECE 0.002  Brier 0.045
```

## In production

Calibrate on data never used for training, and recalibrate more often than you retrain: it is cheap and absorbs shifts in prevalence. Check calibration **per subgroup**: a model can be right on average and wrong in opposite directions for two populations. If positives are extremely scarce, consider anomaly detection or targeted collection of examples.

## Where it breaks

- **Oversampling before splitting.** Copies of the same example land in both training and test.
- **ECE on little data.** With ten cases per bin it is nearly all noise.
- **SMOTE everywhere.** Interpolating between real customers can create impossible ones. Check that it beats simply moving the threshold.

## Exercise: Two repairs without retraining

A model that is overconfident can be fixed with a single number. A model trained on rebalanced data can be corrected with a formula. Neither changes the ranking, so AUC stays the same while decisions improve.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 11
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take an already trained classifier and draw its reliability diagram. **Done when** you have at least halved ECE without changing AUC and checked two subgroups.

## Check your understanding

**1. After oversampling positives, the model's probabilities…**

- **A.** stay correct
- **B.** come out too high
- **C.** become negative

<details>
<summary>Answer</summary>

**B.** The model saw a world with more positives than reality.

</details>

**2. Does Platt scaling change the ranking of cases?**

- **A.** No: it is a monotonic transform
- **B.** Yes, always
- **C.** Only for rare classes

<details>
<summary>Answer</summary>

**A.** It changes values, not who ranks above whom: AUC stays the same.

</details>

## Go deeper

- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)

---

[← 10. Metrics that answer the right question](../10-classification-metrics/README.md) &nbsp;·&nbsp; [12. Building features that matter →](../12-feature-engineering/README.md)
