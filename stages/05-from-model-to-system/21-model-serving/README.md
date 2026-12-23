[ML Engineer from scratch](../../../README.md) / [From model to system](../README.md)

# Putting a model behind an API

Contracts, tests, containers and releases you can undo.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/21-model-serving/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/model-serving)

## Why you need it

A model creates value when something uses it. Going from file to service adds new problems: malformed input, traffic spikes, coexisting versions, a release gone wrong at 6 p.m. on a Friday.

## How it works

First choice, **when** to compute: in batch if the answer can wait, in real time if it depends on what the user is doing now.

An API needs five things: a **schema** that rejects impossible input, the model loaded **once** at startup, separate **health** checks, the **version** in every response, a log of predictions.

Releases go in stages: **shadow** (the new model gets a copy of traffic, its answers are unused), **canary** (a small real share), then everyone. At each step going back must be one command.

## Build it

A service with validation, health checks, a shadow model and tests, without starting any server.

```python
from contextlib import asynccontextmanager
import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X = np.c_[rng.uniform(18, 90, 2000), rng.uniform(0, 5000, 2000)]
y = (X[:, 0] / 90 - X[:, 1] / 5000 + rng.normal(0, .2, 2000) > 0).astype(int)
trained = {"v1": LogisticRegression(max_iter=500).fit(X[:200], y[:200]),
           "v2": LogisticRegression(max_iter=500).fit(X, y)}

MODELS, SHADOW_LOG = {}, []

@asynccontextmanager
async def lifespan(app):
    MODELS.update(live=("v1", trained["v1"]), shadow=("v2", trained["v2"]))   # load once, not per request
    yield
    MODELS.clear()

app = FastAPI(lifespan=lifespan)

class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")              # a typo in a field name must not pass silently
    age: int = Field(ge=16, le=110)
    balance: float = Field(ge=-1e5, le=1e7)

class Prediction(BaseModel):
    probability: float
    version: str

def score(slot, c):
    version, model = MODELS[slot]
    return version, float(model.predict_proba([[c.age, c.balance]])[0, 1])

@app.get("/live")
def live(): return {"ok": True}

@app.get("/ready")
def ready():
    if "live" not in MODELS: raise HTTPException(503, "model not loaded")
    return {"version": MODELS["live"][0]}

@app.post("/predict")
def predict(c: Customer, later: BackgroundTasks) -> Prediction:
    version, p = score("live", c)
    later.add_task(lambda: SHADOW_LOG.append((p, score("shadow", c)[1])))      # never delays the user
    return Prediction(probability=round(p, 4), version=version)

with TestClient(app) as client:
    print(client.get("/ready").json())
    print(client.post("/predict", json={"age": 70, "balance": 300}).json())
    print("age 700  ->", client.post("/predict", json={"age": 700, "balance": 300}).status_code)
    print("typo     ->", client.post("/predict", json={"age": 70, "balanse": 300}).status_code)
    for a, b in X[:100]: client.post("/predict", json={"age": int(a), "balance": float(b)})
gap = np.array(SHADOW_LOG)
print(f"shadow compared on {len(gap)} requests, mean gap {np.abs(gap[:, 0] - gap[:, 1]).mean():.3f}, "
      f"decisions that would flip {((gap > .5)[:, 0] != (gap > .5)[:, 1]).mean():.0%}")
```

Run it: `python learn.py run 21`. On a laptop CPU it prints (times will differ):

```text
{'version': 'v1'}
{'probability': 0.9971, 'version': 'v1'}
age 700  -> 422
typo     -> 422
shadow compared on 101 requests, mean gap 0.023, decisions that would flip 3%
```

## In production

In the container use a small base image, a non-root user and pinned dependencies. Decide whether the model lives inside the image (simple, one version) or is downloaded at startup (light images, slow start). Set a timeout and a fallback answer for when the model does not respond: a simple rule beats an error page.

## Where it breaks

- **`async` functions with heavy computation.** They block all other requests. For CPU work use plain functions, as here.
- **Different library versions** in training and serving. The model loads with a warning and answers differently.
- **No prediction log.** When true labels arrive you will have nothing to compare them with.

## Exercise: Swap models without dropping a request

Releasing a new version should be boring. Write the slot that holds the live model: it validates a candidate before exposing it, swaps in one step while other threads are predicting, can roll back, and lets a **shadow** model see real traffic without any effect on users.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 21
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Deploy a model in a container on a free cloud tier. **Done when** you go from v1 to v2 and back without a failed request while a script keeps calling the API.

## Check your understanding

**1. Predictions are needed once a day for all customers. What do you build?**

- **A.** A real-time API
- **B.** A batch job that writes a table
- **C.** A streaming system

<details>
<summary>Answer</summary>

**B.** Batch is simpler, cheaper and easy to redo. Real time needs a reason.

</details>

**2. Difference between liveness and readiness?**

- **A.** None
- **B.** Readiness measures latency
- **C.** Liveness: the process is alive. Readiness: the model is loaded and can take traffic

<details>
<summary>Answer</summary>

**C.** Mix them up and requests reach a service still loading its weights.

</details>

## Go deeper

- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Docker: Building best practices](https://docs.docker.com/build/building/best-practices/)

---

[← 20. Experiments you can defend](../20-experiment-tracking/README.md) &nbsp;·&nbsp; [22. Training-serving skew →](../22-training-serving-skew/README.md)
