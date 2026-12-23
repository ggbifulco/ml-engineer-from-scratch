[ML Engineer from scratch](../../../README.md) / [Not being fooled](../README.md)

# Splitting data and stopping leakage

Why a model that is perfect in the lab fails on day one.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/09-data-splits-leakage/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/data-splits-leakage)

## Why you need it

The test set simulates the future. If a piece of the past slips in, or training has peeked, the number you present is fiction. It is the most expensive mistake in the trade because it looks like success.

## How it works

You need three sets: **training** to learn, **validation** to choose, **test** to measure once only. The question behind the split is: *what will be new when the model is really at work?*

- New users, patients, shops → split by **group**.
- New days → split by **time**: training before, test after.
- Rare classes → **stratified** split.

The commonest leaks: preprocessing fitted on everything, near-duplicates across the two sides, features that exist only **after** the event to predict. If the result is too good, look for the leak before celebrating.

## Build it

**Completely random** labels: no honest model can beat 50%. See how easy it is to get gorgeous numbers from a wrong procedure.

```python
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
```

Run it: `python learn.py run 9`. On a laptop CPU it prints (times will differ):

```text
split by row     100%   <- recognises the patient
split by patient 51%   <- the truth
features chosen outside the folds 84%   inside 50%
```

## In production

Put every transformation inside a pipeline so it is fitted only on the right fold. For each feature record **when** it becomes available and compare that with prediction time. Save the id lists of each set along with the model. Keep one last untouched test set and count its uses: after ten looks it has become validation.

## Where it breaks

- **The oracle feature.** `account_closed_at` predicts churn superbly: it is filled in when the customer has already left.
- **Duplicates.** Resized images or copied texts land on both sides. Look for similarity, not only equality.
- **Random cross-validation on time series.** The model interpolates between yesterday and tomorrow.

## Exercise: Splits that do not cheat

Two splits you will need all the time and that a random shuffle gets wrong: by group (the same patient never on both sides) and by time, with a gap that removes training rows whose label was not yet known.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 9
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a public notebook with excellent results and hunt for a leak. **Done when** you find one and show the score before and after the fix, or document the six checks that revealed nothing.

## Check your understanding

**1. You have 10 X-rays per patient. How do you split?**

- **A.** All images of a patient on the same side
- **B.** Randomly by image
- **C.** First 8 in training, last 2 in test

<details>
<summary>Answer</summary>

**A.** Otherwise the model recognises the patient, not the disease.

</details>

**2. You normalise the whole dataset, then split. Is that a problem?**

- **A.** No, it is just a scale
- **B.** Only with neural networks
- **C.** Yes: mean and deviation carry information from the test set

<details>
<summary>Answer</summary>

**C.** Any transform that learns from data must be fitted on training only.

</details>

## Go deeper

- [Leakage and the Reproducibility Crisis in ML-based Science](https://reproducible.cs.princeton.edu/)
- [scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

---

[← 8. Clustering and PCA without labels](../../02-classic-models/08-clustering-pca/README.md) &nbsp;·&nbsp; [10. Metrics that answer the right question →](../10-classification-metrics/README.md)
