[ML Engineer from scratch](../../../README.md) / [Not being fooled](../README.md)

# Building features that matter

Categories, dates, aggregates and target encoding without cheating.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/12-feature-engineering/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/feature-engineering)

## Why you need it

On tabular data one apt feature is worth a hundred hyperparameter trials. "Amount" says little, "amount divided by the customer's average spend" says almost everything. Features are where domain knowledge enters the model.

## How it works

The transformations that pay off most often:

- **Ratios and differences** against a reference: the customer, the category, the previous month.
- **Aggregates over time**: counts and means over the last 7 and 30 days, computed only on the past.
- **Cyclic time**: hour and month on a circle, with sine and cosine.
- **Categories**: one-hot when few, **target encoding** when many. The latter replaces the category with the mean target, but only **out of fold** and smoothed towards the global mean.
- **Missing values**: the fact that something is missing is often informative. Add an indicator.

## Build it

Target encoding done wrong and done right, on categories that have **no effect at all** on the target.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

n = 6000
df = pd.DataFrame({"shop": rng.integers(0, 2000, n), "y": rng.integers(0, 2, n)})   # pure noise
train, test = df[:4000].copy(), df[4000:].copy()

def encode(keys, y, on, smooth):
    prior, g = y.mean(), y.groupby(keys).agg(["sum", "count"])
    table = (g["sum"] + smooth * prior) / (g["count"] + smooth)     # few examples: stay near the prior
    return on.map(table).fillna(prior)                             # unseen category: the prior

def out_of_fold(d, smooth=20, k=5):
    out, fold = pd.Series(index=d.index, dtype=float), rng.integers(0, k, len(d))
    for f in range(k):
        rest = d[fold != f]
        out[fold == f] = encode(rest["shop"], rest["y"], d["shop"][fold == f], smooth)
    return out

corr = lambda a, b: np.corrcoef(a, b)[0, 1]
naive_tr = encode(train["shop"], train["y"], train["shop"], 0)
naive_te = encode(train["shop"], train["y"], test["shop"], 0)
print(f"naive      : correlation in training {corr(naive_tr, train['y']):+.2f}, on new data {corr(naive_te, test['y']):+.2f}")
print(f"out of fold: correlation in training {corr(out_of_fold(train), train['y']):+.2f}")

# Point-in-time aggregate: only the past, never the current row
tx = pd.DataFrame({"user": [1, 1, 1, 2, 2], "day": pd.to_datetime(
    ["2026-01-01", "2026-01-05", "2026-01-20", "2026-01-02", "2026-01-03"]), "amount": [10, 30, 200, 5, 7.]})
tx = tx.sort_values(["user", "day"])
past = tx.set_index("day").groupby("user")["amount"].rolling("30D", closed="left").mean()
tx["usual"] = past.to_numpy()
tx["ratio"] = tx["amount"] / tx["usual"]
print(tx)

hour = np.array([23, 0, 12]); circle = np.c_[np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
print("distance 23h-0h %.2f, 23h-12h %.2f" % (np.linalg.norm(circle[0] - circle[1]), np.linalg.norm(circle[0] - circle[2])))
```

Run it: `python learn.py run 12`. On a laptop CPU it prints (times will differ):

```text
naive      : correlation in training +0.67, on new data -0.02
out of fold: correlation in training +0.03
   user        day  amount  usual  ratio
0     1 2026-01-01    10.0    NaN    NaN
1     1 2026-01-05    30.0   10.0    3.0
2     1 2026-01-20   200.0   20.0   10.0
3     2 2026-01-02     5.0    NaN    NaN
4     2 2026-01-03     7.0    5.0    1.4
distance 23h-0h 0.26, 23h-12h 1.98
```

## In production

Every feature is code to maintain. Add it only if it improves validation beyond noise, and periodically try removing them in groups. Keep a catalogue: definition, source, availability time, owner. The hard part is not computing it in the notebook but computing it **identically** at prediction time.

## Where it breaks

- **Windows that include the present.** A "last 30 days" mean containing the transaction being judged is a leak.
- **New categories in production.** A shop opened yesterday has no encoding: provide a fallback.
- **Feature importance taken literally.** The tree-based kind favours columns with many values. Prefer permutation on validation data.

## Exercise: Features as they were known at the time

Most excellent offline results that collapse in production come from here: a feature computed with data that arrived later. Write the point-in-time join and a trailing-window aggregate that never look ahead.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 12
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

On a transactions dataset create ten features, each with a hypothesis written beforehand. **Done when** you can say which hypotheses held up and the final model uses five at most.

## Check your understanding

**1. Why encode the hour of day with sine and cosine?**

- **A.** To make it smaller
- **B.** So that 23 and 0 come out close
- **C.** Because trees require it

<details>
<summary>Answer</summary>

**B.** As plain numbers, 23 and 0 sit at opposite ends.

</details>

**2. Target encoding computed on all training rows…**

- **A.** is safe
- **B.** is slower
- **C.** includes the row's own label: it is leakage

<details>
<summary>Answer</summary>

**C.** A category with a single example becomes the label itself.

</details>

## Go deeper

- [scikit-learn: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Kaggle Learn: Feature Engineering](https://www.kaggle.com/learn/feature-engineering)

---

[← 11. Rare classes and honest probabilities](../11-calibration-imbalance/README.md) &nbsp;·&nbsp; [13. Forecasting time series →](../13-time-series/README.md)
