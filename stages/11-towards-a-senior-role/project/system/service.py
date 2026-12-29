"""Decides on a payment while the customer waits"""
from features import Online
from release import load


class Service:
    def __init__(self, folder):
        self.folder, self.features = folder, Online()

    def score(self, payment):
        """(probability of fraud, True if the payment is blocked)"""
        bundle = load(self.folder)
        x = self.features.compute(payment)
        p = float(bundle["model"].predict_proba(x[None])[0, 1])
        return p, p > bundle["threshold"]

    def confirm(self, customer, day):
        self.features.confirm(customer, day)
