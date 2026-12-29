"""Decides on a payment while the customer waits"""
from pathlib import Path

from features import Online
from release import load


class Service:
    def __init__(self, folder):
        self.file, self.features, self.seen = Path(folder) / "model.pkl", Online(), None

    def score(self, payment):
        """(probability of fraud, True if the payment is blocked)"""
        stamp = self.file.stat().st_mtime_ns
        if stamp != self.seen:  # read the model again only when it changes
            self.bundle, self.seen = load(self.file.parent), stamp
        x = self.features.compute(payment)
        p = float(self.bundle["model"].predict_proba(x[None])[0, 1])
        return p, p > self.bundle["threshold"]

    def confirm(self, customer, day):
        self.features.confirm(customer, day)
