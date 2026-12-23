"""Putting a model behind an API

Contracts, tests, containers and releases you can undo.
https://futureintelligence.space/academy/paths/ml-engineer/model-serving
"""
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
