"""Where the model in use is kept, and how it is replaced"""
import pickle
from pathlib import Path


def publish(folder, bundle, recent):
    """Puts a new bundle online. recent: the latest payments with a known outcome. True if it was published"""
    with open(Path(folder) / "model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    return True


def load(folder):
    with open(Path(folder) / "model.pkl", "rb") as f:
        return pickle.load(f)
