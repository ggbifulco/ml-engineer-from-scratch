[ML Engineer from scratch](../../../README.md) / [From model to system](../README.md)

# Training-serving skew

One definition for each feature, computed at the right moment.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/22-training-serving-skew/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/training-serving-skew)

## Why you need it

The model does great offline and badly in production, with not one error in the logs. Very often the cause is mundane: the same feature computed in two ways. In SQL for training, in another language for serving, with different rounding or time zone.

## How it works

Differences arise in three places:

- **Code**: two implementations of the same formula. Remedy: a single function used in both places.
- **Time**: in training you use today's value for an event in March. Remedy: an *as-of* join, taking the last value known before the event.
- **Freshness**: in training the aggregate is exact, in production it refreshes nightly. Remedy: simulate the same delay in training.

The definitive check is **direct comparison**: log the features used in production, recompute them offline for the same requests, count the differences.

## Build it

A wrong join and a point-in-time one, then an automatic check that exposes a diverging implementation.

```python
import numpy as np, pandas as pd

# Feature history: each row says from when a value was KNOWN (not when it happened)
history = pd.DataFrame({"user": [1, 1, 1, 2], "score": [10, 20, 90, 50],
                        "known_at": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-15", "2026-01-10"])})
events = pd.DataFrame({"user": [1, 1, 2, 2], "label": [0, 1, 0, 1],
                       "at": pd.to_datetime(["2026-01-20", "2026-03-01", "2026-01-05", "2026-03-01"])})

latest = events.merge(history.groupby("user").tail(1)[["user", "score"]], on="user")
as_of = pd.merge_asof(events.sort_values("at"), history.sort_values("known_at"),
                      left_on="at", right_on="known_at", by="user", direction="backward")
print("latest value (leaks the future):", latest.sort_values("at")["score"].tolist())
print("as of the event                :", as_of["score"].tolist())

# One definition, used by both the batch job and the API
def spend_ratio(amount: float, avg_30d: float | None) -> float:
    """Amount relative to the customer's habit. No history: neutral value 1."""
    return 1.0 if not avg_30d else round(amount / avg_30d, 4)

def reimplemented(amount, avg_30d):                 # what someone rewrote in the serving code
    return 0.0 if not avg_30d else float(int(amount / avg_30d))

rng = np.random.default_rng(0)
requests = [(float(a), None if rng.random() < .1 else float(m))
            for a, m in zip(rng.gamma(2, 40, 2000), rng.gamma(4, 20, 2000))]

def parity(offline, online, tol=1e-6):
    a = np.array([offline(*r) for r in requests]); b = np.array([online(*r) for r in requests])
    bad = np.abs(a - b) > tol
    i = int(bad.argmax())
    return f"{bad.mean():.1%} mismatched" + (f", e.g. input {requests[i]} -> offline {a[i]}, online {b[i]}" if bad.any() else "")

print("shared function:", parity(spend_ratio, spend_ratio))
print("rewritten one  :", parity(spend_ratio, reimplemented))
```

Run it: `python learn.py run 22`. On a laptop CPU it prints (times will differ):

```text
latest value (leaks the future): [50, 90, 90, 50]
as of the event                : [nan, 10.0, 20.0, 50.0]
shared function: 0.0% mismatched
rewritten one  : 100.0% mismatched, e.g. input (73.37240269810208, None) -> offline 1.0, online 0.0
```

## In production

Store features **together with the prediction**: over time they become the best training set possible, because they are exactly what the model saw. Run the parity check daily on a sample and alert above 1% mismatches. A feature store solves the same problems for many teams, at the price of one more system to run.

## Where it breaks

- **Event date and availability date confused.** A transfer of 3 March loaded on the 5th was not known on the 4th.
- **Missing values handled differently.** `NaN` offline, `0` online: to the model these are two worlds.
- **The model changes its own data.** If you block suspicious transactions you never learn whether they were. Let a small random share through where the risk allows it.

## Exercise: A parity check that explains itself

"2% of rows differ" does not tell anybody what to fix. Compare offline and online features and name the likely **cause** of each difference: missing handled differently, wrong unit, rounding.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 22
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

For an existing model write the parity check on five features. **Done when** you have found and fixed a difference, or have a week of comparisons below 0.1%.

## Check your understanding

**1. What is a point-in-time correct join?**

- **A.** A join between tables of the same day
- **B.** A join using, for each event, only values known at that moment
- **C.** A join run in real time

<details>
<summary>Answer</summary>

**B.** Otherwise training sees values updated after the event.

</details>

**2. Do you need a feature store right away?**

- **A.** Yes, always
- **B.** Only with deep learning
- **C.** No: a shared function and a table are often enough

<details>
<summary>Answer</summary>

**C.** It pays off when many models and teams reuse the same features in real time.

</details>

## Go deeper

- [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)
- [Feast: open source feature store](https://docs.feast.dev/)

---

[← 21. Putting a model behind an API](../21-model-serving/README.md) &nbsp;·&nbsp; [23. A/B testing for models →](../../06-keeping-it-alive/23-ab-testing/README.md)
