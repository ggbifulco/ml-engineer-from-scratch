"""Trains the model and declares how good it is"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import training_table
from world import cost


def train(payments):
    """A bundle: the model, the threshold above which a payment is blocked, the AUC we promise"""
    X, y = training_table(payments)
    cents = np.array([p["cents"] for p in payments])
    a, b = int(len(y) * 0.6), int(len(y) * 0.8)  # past, then present, then future: never shuffled
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[:a], y[:a])
    p = model.predict_proba(X)[:, 1]
    options = np.linspace(0.005, 0.6, 120)
    threshold = min(options, key=lambda t: cost(p[a:b] > t, y[a:b], cents[a:b]))
    return {"model": model, "threshold": float(threshold), "auc": float(roc_auc_score(y[b:], p[b:]))}
