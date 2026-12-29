"""ML platforms in the cloud: SageMaker, Azure ML and the model registry

A GPU notebook left running costs 1,285 dollars a month. You rebuild on a small scale the four pieces of every platform, from the training job to the endpoint, and learn to choose the one that costs least.
https://futureintelligence.space/academy/paths/ml-engineer/ml-platforms-cloud
"""
import json, os, pathlib, subprocess, sys, tempfile
import numpy as np, pandas as pd

SCRIPT = '''
import argparse, json, os, pathlib
import joblib, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

args = argparse.ArgumentParser()
args.add_argument("--C", type=float, default=1.0)
args = args.parse_args()
data, out = pathlib.Path(os.environ["SM_CHANNEL_TRAIN"]), pathlib.Path(os.environ["SM_MODEL_DIR"])

d = pd.concat(pd.read_csv(f) for f in sorted(data.glob("*.csv")))
train, valid = d[d["day"] < 60], d[d["day"] >= 60]
x = ["calls", "age"]
model = LogisticRegression(C=args.C, max_iter=1000).fit(train[x], train["left"])
auc = roc_auc_score(valid["left"], model.predict_proba(valid[x])[:, 1])
joblib.dump(model, out / "model.joblib")
(out / "metrics.json").write_text(json.dumps({"auc": round(auc, 3)}))
print(f"rows {len(d)}  auc {auc:.3f}")
'''
cloud = pathlib.Path(tempfile.mkdtemp())                    # our pretend S3
(cloud / "data").mkdir(); (cloud / "code").mkdir()
(cloud / "code/train.py").write_text(SCRIPT)
rng = np.random.default_rng(0)
d = pd.DataFrame({"day": rng.integers(0, 90, 6000), "calls": rng.poisson(1.5, 6000),
                  "age": rng.integers(18, 90, 6000)})
risk = 1 / (1 + np.exp(1.2 - .9 * d["calls"] + .03 * d["age"]))
d["left"] = (rng.random(6000) < risk).astype(int)
d.to_csv(cloud / "data/customers.csv", index=False)

def training_job(name, params):
    """What the platform does: an empty machine, data in, script, model out, machine off."""
    machine = pathlib.Path(tempfile.mkdtemp())
    for folder in ("train", "model"): (machine / folder).mkdir()
    for f in (cloud / "data").iterdir():
        (machine / "train" / f.name).write_bytes(f.read_bytes())
    env = os.environ | {"SM_CHANNEL_TRAIN": str(machine / "train"),
                        "SM_MODEL_DIR": str(machine / "model")}
    options = [s for k, v in params.items() for s in (f"--{k}", str(v))]
    done = subprocess.run([sys.executable, str(cloud / "code/train.py"), *options],
                          env=env, capture_output=True, text=True)
    if done.returncode:
        return {"job": name, "status": "Failed", "log": done.stderr.strip().splitlines()[-1]}
    saved = cloud / "models" / name
    saved.mkdir(parents=True)
    for f in (machine / "model").iterdir():
        (saved / f.name).write_bytes(f.read_bytes())
    return {"job": name, "status": "Completed", "log": done.stdout.strip(),
            **json.loads((saved / "metrics.json").read_text())}

print(training_job("churn-001", {"C": 1.0}))
print(training_job("churn-002", {"C": "high"}))

CPU, GPU = 0.276, 1.76                                      # dollars per hour, Frankfurt, Dec 2026
month = {"notebook with GPU, always on": GPU * 730,
         "the same, 8 hours for 21 days": GPU * 8 * 21,
         "CPU notebook 8 hours + 20 training jobs of 1 hour": CPU * 8 * 21 + GPU * 20}
for name, cost in month.items():
    print(f"{cost:7,.0f} dollars   {name}")

def spot(hours, per_hour, save_every, seed):
    """Hours paid to finish, on a machine that may be taken away at any moment."""
    r, done, paid = np.random.default_rng(seed), 0.0, 0.0
    while done < hours:
        lasts = r.exponential(1 / per_hour)                 # until the next interruption
        run = min(lasts, hours - done)
        paid += run
        reached = done + run
        done = hours if reached >= hours else reached // save_every * save_every
    return paid

for save_every, label in ((1000, "no checkpoint"), (1, "checkpoint every hour")):
    paid = np.mean([spot(10, .15, save_every, s) for s in range(2000)])
    print(f"{label:22} hours paid {paid:5.1f}   cost {paid * GPU * .4:5.1f} dollars")
print(f"{'normal machine':22} hours paid  10.0   cost {10 * GPU:5.1f} dollars")

def serving_costs(per_month, seconds=.2):
    """Dollars per month for the same model, offered in three ways."""
    return {"always on": 2 * CPU * 730,                     # two copies, in two buildings
            "serverless": per_month * seconds * .00008,     # 4 GB, paid by the second of work
            "nightly batch": 30 * .5 * CPU}                 # half an hour each night

for n in (10_000, 1_000_000, 50_000_000):
    prices = "   ".join(f"{k} {v:7,.2f}" for k, v in serving_costs(n).items())
    print(f"{n:>10,} requests: {prices}")
limit = 2 * CPU * 730 / (.2 * .00008)
print(f"always on costs less than serverless from {limit:,.0f} requests per month")

class Registry:
    """Versions that never change, labels that move, and a rule on who may move them."""
    def __init__(self): self.versions, self.labels, self.history = [], {}, []
    def register(self, job, metrics, data, code, by):
        self.versions.append({"version": len(self.versions) + 1, "job": job, "auc": metrics,
                              "data": data, "code": code, "by": by, "status": "Pending"})
        return len(self.versions)
    def approve(self, version, by):
        v = self.versions[version - 1]
        if v["by"] == by:
            raise PermissionError(f"{by} trained it: someone else must approve")
        v["status"] = "Approved"
    def promote(self, version):
        if self.versions[version - 1]["status"] != "Approved":
            raise PermissionError(f"version {version} is not approved")
        self.history.append(self.labels.get("champion"))
        self.labels["champion"] = version
    def rollback(self):
        self.labels["champion"] = self.history.pop()

registry = Registry()
for job, auc, data in (("churn-001", .741, "2026-10"), ("churn-009", .755, "2026-11")):
    n = registry.register(job, auc, data, code="a41f9c", by="ada")
    for action in (lambda: registry.promote(n), lambda: registry.approve(n, "ada"),
                   lambda: registry.approve(n, "bruno"), lambda: registry.promote(n)):
        try: action()
        except PermissionError as e: print("refused:", e)
for k, v in registry.versions[registry.labels["champion"] - 1].items():
    print(f"  {k:8} {v}")
registry.rollback()
print("after the rollback: version", registry.labels["champion"])

def search(max_jobs, together, minutes=30):
    """Random search: each group of jobs runs at the same time on separate machines."""
    r, best, clock, story = np.random.default_rng(3), 0, 0, []
    while max_jobs > 0:
        n = min(together, max_jobs)
        c = 10 ** r.uniform(-4, 3, n)
        auc = .755 - .012 * (np.log10(c) - .3) ** 2 + r.normal(0, .002, n)
        best, clock, max_jobs = max(best, auc.max()), clock + minutes, max_jobs - n
        story.append((clock, round(best, 3)))
    return clock, best, story

for together in (1, 4, 20):
    clock, best, _ = search(20, together)
    print(f"{together:2} at a time: {clock / 60:4.1f} hours   cost {20 * .5 * CPU:.2f} dollars   "
          f"best AUC {best:.3f}")
