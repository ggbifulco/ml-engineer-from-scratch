"""Where the model in use is kept, and how it is replaced"""
import os
import pickle
from pathlib import Path

import numpy as np

from features import training_table
from world import cost


def euros_lost(bundle, X, y, cents):
    return cost(bundle["model"].predict_proba(X)[:, 1] > bundle["threshold"], y, cents)


def publish(folder, bundle, recent):
    """Puts a new bundle online. recent: the latest payments with a known outcome. True if it was published"""
    folder = Path(folder)
    current, previous, new = folder / "model.pkl", folder / "previous.pkl", folder / "new.pkl"
    if current.exists():
        X, y = training_table(recent)
        cents = np.array([p["cents"] for p in recent])
        if euros_lost(bundle, X, y, cents) > 1.05 * euros_lost(load(folder), X, y, cents):
            return False
    with open(new, "wb") as f:
        pickle.dump(bundle, f)
    if current.exists():
        previous.write_bytes(current.read_bytes())
    os.replace(new, current)  # all or nothing: whoever reads sees the old one or the new one, never half
    return True


def rollback(folder):
    """Back to the model of before"""
    os.replace(Path(folder) / "previous.pkl", Path(folder) / "model.pkl")


def load(folder):
    with open(Path(folder) / "model.pkl", "rb") as f:
        return pickle.load(f)
