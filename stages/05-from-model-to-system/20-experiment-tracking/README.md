[ML Engineer from scratch](../../../README.md) / [From model to system](../README.md)

# Experiments you can defend

Tracking, hyperparameter search and comparisons with uncertainty.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/20-experiment-tracking/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/experiment-tracking)

## Why you need it

"Which version did we put in production, and on what data?" If the answer is a file called `final_model_v3_ok`, the team has a method problem. Tracking costs three lines and saves the week spent rebuilding a result nobody can reproduce.

## How it works

For each run record: hypothesis, code version, data fingerprint, parameters, seed, metrics, artefacts. The **hypothesis** is the entry everyone skips and the most useful: "I expect X to improve Y because Z".

To search hyperparameters: random search on a log scale, then narrow down. Fix the number of trials in advance.

To compare two models one number each is not enough. Vary the seed, use the same splits for both and look at the **paired difference**: most of the noise is shared and cancels out.

## Build it

A tracker in SQLite, the paired comparison, and a demonstration of how misleading it is to pick the best of many.

```python
import json, sqlite3, subprocess
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE runs(id INTEGER PRIMARY KEY, hypothesis, code, params, seed, score)")

def git_version():
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return "no-git"

def track(hypothesis, params, seed, score):
    db.execute("INSERT INTO runs(hypothesis, code, params, seed, score) VALUES(?,?,?,?,?)",
               (hypothesis, git_version(), json.dumps(params), seed, score))

X, y = make_classification(1500, 20, n_informative=6, flip_y=0.1, random_state=0)
def evaluate(model, seed):
    a, b, c, d = train_test_split(X, y, test_size=0.3, random_state=seed)     # same split for both models
    return model.fit(a, c).score(b, d)

linear, forest = [], []
for seed in range(8):
    linear.append(evaluate(LogisticRegression(), seed))
    forest.append(evaluate(RandomForestClassifier(100, random_state=seed), seed))
    track("interactions matter, so trees should win", {"model": "forest"}, seed, forest[-1])
diff = np.array(forest) - linear
half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
print(f"linear {np.mean(linear):.3f}  forest {np.mean(forest):.3f}")
print(f"paired difference {diff.mean():+.3f} ± {half:.3f}, forest wins {(diff > 0).sum()} of {len(diff)} splits")
print("runs stored:", db.execute("SELECT count(*), round(max(score), 3) FROM runs").fetchone())

# Winner's curse: 200 configurations that are ALL equally good (true accuracy 80%)
rng = np.random.default_rng(0)
val = rng.binomial(300, 0.8, 200) / 300
print(f"best of 200 on validation: {val.max():.1%}   its true accuracy: 80.0%")
```

Run it: `python learn.py run 20`. On a laptop CPU it prints (times will differ):

```text
linear 0.803  forest 0.844
paired difference +0.042 ± 0.009, forest wins 8 of 8 splits
runs stored: (8, 0.86)
best of 200 on validation: 87.7%   its true accuracy: 80.0%
```

## In production

MLflow, Weights & Biases and the like give you an interface, artefacts and a model registry. The registry is the decisive piece: it links "version 14 in production" to the run that produced it. For expensive searches use Optuna, which stops unpromising trials early. Keep failures too: they save someone from repeating them.

## Where it breaks

- **A seed picked because it gave the best result.** It is a hyperparameter that does not generalise.
- **A neglected baseline.** A hundred trials for your method and defaults for the other is not a comparison.
- **Uncommitted changes.** The recorded version does not match what ran. Also record whether the repository was clean.

## Exercise: Is B really better than A?

Two runs with a different seed can differ more than two models. Compare them on the **same** splits, test the paired differences with random sign flips, and summarise the verdict in one honest sentence.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 20
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take two models you believe you compared properly and redo it with eight paired splits. **Done when** you can write a one-sentence conclusion with an interval, even if it is "indistinguishable".

## Check your understanding

**1. You tried 200 configurations and the best beats the baseline by 0.4 points on validation. On the test set it will probably…**

- **A.** gain less
- **B.** gain the same
- **C.** gain more

<details>
<summary>Answer</summary>

**A.** By picking the maximum of many noisy numbers you also picked luck.

</details>

**2. Why does random search often beat a grid?**

- **A.** It is deterministic
- **B.** It uses less memory
- **C.** It tries more distinct values of the few parameters that matter

<details>
<summary>Answer</summary>

**C.** A 5×5 grid tries only 5 values of the important parameter; 25 random trials try 25.

</details>

## Go deeper

- [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html)
- [MLflow documentation](https://mlflow.org/docs/latest/)
- [Optuna](https://optuna.org/)

---

[← 19. From notebook to pipeline](../19-ml-pipelines/README.md) &nbsp;·&nbsp; [21. Putting a model behind an API →](../21-model-serving/README.md)
