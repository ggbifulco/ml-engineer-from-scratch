"""Experiments you can defend

Tracking, hyperparameter search and comparisons with uncertainty.
https://futureintelligence.space/academy/paths/ml-engineer/experiment-tracking
"""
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
