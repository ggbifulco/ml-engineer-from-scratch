[ML Engineer from scratch](../../../README.md) / [From model to system](../README.md)

# From notebook to pipeline

Reproducible steps, validated data and one artefact to move around.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/19-ml-pipelines/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/ml-pipelines)

## Why you need it

A notebook is great for discovering and terrible for repeating: cells run out of order, files on someone's laptop, a filter nobody remembers the reason for. A pipeline turns the discovery into something a colleague can rerun in six months.

## How it works

A training pipeline always has the same stages: **load → validate → split → train → evaluate → decide → save**. Two of them are almost always missing from notebooks:

- **Validate**: a contract on the data, with columns, types, ranges, share of missing values, minimum volume.
- **Decide**: an automatic comparison with the model in use. If it is not better, it does not ship.

Each step is a function with no hidden state: same inputs, same output. Next to the model you save a **manifest**: data fingerprint, code version, parameters, metrics.

## Build it

A complete pipeline in one file, with a data contract and a promotion gate.

```python
import hashlib, json, pathlib, joblib
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

NUM, CAT, TARGET = ["age", "balance"], ["country"], "churned"
CONTRACT = {"age": (16, 110), "balance": (-1e5, 1e7)}

def load(seed=0, n=5000):                                     # stands in for your warehouse query
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"age": r.integers(18, 90, n), "balance": r.normal(2000, 900, n),
                      "country": r.choice(["IT", "FR", "DE"], n)})
    logit = 0.04 * (d["age"] - 60) - d["balance"] / 1500 + (d["country"] == "FR")
    d[TARGET] = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return d

def validate(d):
    problems = [f"missing column {c}" for c in NUM + CAT + [TARGET] if c not in d]
    if not problems:
        problems += [f"{c}: {(~d[c].dropna().between(*r)).sum()} values outside {r}"
                     for c, r in CONTRACT.items() if not d[c].dropna().between(*r).all()]
        problems += [f"{c}: {m:.0%} missing" for c, m in d.isna().mean().items() if m > 0.05]
        if len(d) < 1000: problems.append(f"only {len(d)} rows")
    if problems: raise ValueError("data contract broken: " + "; ".join(problems))
    return d

def build(params):
    prep = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return make_pipeline(prep, HistGradientBoostingClassifier(random_state=0, **params))

def run(d, params, store=pathlib.Path("registry"), min_gain=0.0):
    validate(d); store.mkdir(exist_ok=True)
    # stable split: a customer never changes side when new rows arrive
    side = pd.util.hash_pandas_object(d[NUM + CAT], index=False) % 5 == 0
    model = build(params).fit(d.loc[~side, NUM + CAT], d.loc[~side, TARGET])
    score = average_precision_score(d.loc[side, TARGET], model.predict_proba(d.loc[side, NUM + CAT])[:, 1])
    current = json.loads((store / "manifest.json").read_text()) if (store / "manifest.json").exists() else None
    if current and score <= current["ap"] + min_gain:
        return f"rejected: {score:.3f} does not beat {current['ap']:.3f}"
    joblib.dump(model, store / "model.joblib")
    manifest = {"ap": score, "params": params, "rows": len(d),
                "data": hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()[:12]}
    (store / "manifest.json").write_text(json.dumps(manifest))
    return f"promoted: {score:.3f}"

data = load()
print(run(data, {"max_iter": 3}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
print(run(data, {"max_iter": 60, "learning_rate": 0.05}))
broken = data.assign(age=data["age"] * 12)                    # someone switched to months
try: run(broken, {})
except ValueError as e: print(e)
```

Run it: `python learn.py run 19`. On a laptop CPU it prints (times will differ):

```text
promoted: 0.514
promoted: 0.525
rejected: 0.525 does not beat 0.525
data contract broken: age: 5000 values outside (16, 110)
```

## In production

An orchestrator (Airflow, Dagster, Prefect) is for scheduling, retrying and alerting: the logic stays in your functions so you can also run it locally. Pin dependency versions with a lockfile. `joblib` and `pickle` files execute code when opened: load them only from your own sources.

## Where it breaks

- **Steps that cannot be repeated.** Rerunning after a failure doubles the rows. Each step must overwrite, not append.
- **Comparing on different tests.** The new model on today's data, the old one with its number from six months ago. Re-score both on the same data.
- **Contracts that are too tight.** If the pipeline stops every Monday, someone will switch the checks off.

## Exercise: Run only what changed

A pipeline is trustworthy when the same inputs give the same outputs and nothing runs twice for no reason. Build a tiny one: fingerprint code, parameters and upstream results, and reuse a step only if all three match.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 19
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Convert one of your notebooks into a pipeline started by a single command. **Done when** someone runs it on another machine and gets the same manifest, apart from the date.

## Check your understanding

**1. Why save preprocessing and model together?**

- **A.** It takes less space
- **B.** You cannot apply a mismatched version by mistake
- **C.** It is faster

<details>
<summary>Answer</summary>

**B.** A model with the wrong scaler raises nothing: it gives wrong predictions.

</details>

**2. When should a training pipeline stop?**

- **A.** As soon as data breaks the contract
- **B.** Never, a model is better than none
- **C.** Only when out of memory

<details>
<summary>Answer</summary>

**A.** A visible failure today costs less than a model trained on corrupt data.

</details>

## Go deeper

- [scikit-learn: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)

---

[← 18. Attention, one tensor at a time](../../04-essential-deep-learning/18-attention/README.md) &nbsp;·&nbsp; [20. Experiments you can defend →](../20-experiment-tracking/README.md)
