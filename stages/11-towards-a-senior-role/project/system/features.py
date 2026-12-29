"""Turns payments into numbers, twice: all together for the training, one at a time for the service"""
import numpy as np

NAMES = ["log of the amount", "amount / usual amount", "payments in the last 24 hours", "foreign", "frauds in the last 14 days"]


def training_table(payments):
    """(X, y) from a list of past payments"""
    customer = np.array([p["customer"] for p in payments])
    day = np.array([p["day"] for p in payments])
    euros = np.array([p["cents"] for p in payments]) / 100
    fraud = np.array([p["fraud"] for p in payments])
    X = np.zeros((len(payments), len(NAMES)))
    for c in np.unique(customer):
        i = np.flatnonzero(customer == c)
        usual = euros[i].mean()
        for j in i:
            before = i[day[i] <= day[j]]
            X[j] = [np.log(euros[j]), euros[j] / usual, (day[before] > day[j] - 1).sum(), payments[j]["foreign"],
                    (fraud[before] & (day[before] > day[j] - 14)).sum()]
    return X, fraud.astype(int)


class Online:
    """The same features, for the payment that is arriving now"""

    def __init__(self):
        self.payments, self.frauds = [], []

    def compute(self, p):
        self.payments.append(p)
        mine = [q for q in self.payments if q["customer"] == p["customer"]]
        usual = np.mean([q["cents"] for q in mine])
        recent = sum(q["day"] > p["day"] - 1 for q in mine)
        frauds = sum(c == p["customer"] and p["day"] - 14 < d for c, d in self.frauds)
        return np.array([np.log(p["cents"]), p["cents"] / usual, recent, p["foreign"], frauds])

    def confirm(self, customer, day):
        """The company has just found out that a payment of this customer was a fraud"""
        self.frauds.append((customer, day))
