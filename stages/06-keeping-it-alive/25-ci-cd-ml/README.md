[ML Engineer from scratch](../../../README.md) / [Keeping it alive](../README.md)

# CI/CD for machine learning

Testing code, data and model, and releasing with a safe way back.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/25-ci-cd-ml/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/ci-cd-ml)

## Why you need it

In an ML system behaviour can change for three reasons: code, data, model. Traditional tests cover only the first. Without a net for the other two each release is an act of faith, and teams stop releasing.

## How it works

Three levels of checks, from most to least frequent:

- **On every change** (minutes): function tests, data contract on a sample, a tiny training run checking that loss falls.
- **On every new model** (tens of minutes): overall and per-subgroup metric against the current model, **behavioural tests**, latency and size.
- **On release**: shadow, canary, automatic rollback when a guardrail worsens.

Behavioural tests are the most instructive. **Invariance**: what should not matter does not. **Direction**: more debt, risk no lower. **Minimum**: obvious cases you cannot get wrong.

## Build it

A release gate that rejects a model with a better metric but unacceptable behaviour.

```python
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
```

Run it: `python learn.py run 25`. On a laptop CPU it prints (times will differ):

```text
current: RELEASE
   PASS metric not worse (0.772 vs 0.772)
   PASS invariant to postcode (max change 0.00)
   PASS more debt never lowers risk (0.0% violations)
   PASS obvious cases
   PASS fast enough

candidate: BLOCKED
   PASS metric not worse (0.791 vs 0.772)
   FAIL invariant to postcode (max change 0.55)
   FAIL more debt never lowers risk (2.3% violations)
   PASS obvious cases
   PASS fast enough
```

## In production

In GitHub Actions two workflows are enough: one on pull requests with fast tests, one scheduled or manual that trains, evaluates and registers the candidate. Keep thresholds in a versioned file so loosening one needs a review. Rehearse rollback **before** you need it, including restoring preprocessing and threshold.

## Where it breaks

- **Tests that fail at random.** Without fixed seeds and sensible tolerances the team learns to rerun until green.
- **Dropping the sensitive column is not enough.** Other variables rebuild it: measure outcomes by group.
- **Model and code released separately** with no compatibility check.

## Exercise: The gate that blocks bad models

A better average can hide a disaster for a small group of users. Write a release gate that compares candidate and live model overall, by segment, on latency and on cases that must never break, and explains every refusal.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 25
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Add the release gate with at least six checks to one of your repositories. **Done when** three deliberately flawed models are blocked, each by a different check.

## Check your understanding

**1. An invariance test checks that…**

- **A.** an irrelevant change in the input does not change the prediction
- **B.** accuracy is high
- **C.** the code compiles

<details>
<summary>Answer</summary>

**A.** Changing the customer's name must not change credit risk.

</details>

**2. What should run on every pull request?**

- **A.** Full training
- **B.** Fast tests and a tiny training run on reduced data
- **C.** Nothing, test in production

<details>
<summary>Answer</summary>

**B.** A check that takes hours gets bypassed.

</details>

## Go deeper

- [Google Cloud: MLOps continuous delivery and automation pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [Beyond Accuracy: Behavioral Testing with CheckList](https://arxiv.org/abs/2005.04118)

---

[← 24. Drift: noticing the world has changed](../24-drift-monitoring/README.md) &nbsp;·&nbsp; [26. Quantization: the same weights in fewer bits →](../26-quantization/README.md)
