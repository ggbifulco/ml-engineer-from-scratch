"""From notebook to pipeline

Reproducible steps, validated data and one artefact to move around.
https://futureintelligence.space/academy/paths/ml-engineer/ml-pipelines
"""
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
