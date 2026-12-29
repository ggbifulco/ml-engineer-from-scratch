"""Turns payments into numbers. One piece of code, used both by the training and by the service"""
from collections import deque

import numpy as np

NAMES = ["log of the amount", "amount / usual amount", "payments in the last 24 hours", "foreign", "frauds in the last 14 days"]


class Online:
    """The features of the payment that is arriving now, from what the company knows at this moment"""

    def __init__(self):
        self.total, self.count, self.recent, self.frauds = {}, {}, {}, {}

    def compute(self, p):
        c, euros = p["customer"], p["cents"] / 100
        self.total[c], self.count[c] = self.total.get(c, 0) + euros, self.count.get(c, 0) + 1
        recent = self.recent.setdefault(c, deque())
        recent.append(p["day"])
        while recent[0] <= p["day"] - 1:
            recent.popleft()
        frauds = sum(p["day"] - 14 < d for d in self.frauds.get(c, []))
        return np.array([np.log(euros), euros * self.count[c] / self.total[c], len(recent), p["foreign"], frauds])

    def confirm(self, customer, day):
        """The company has just found out that a payment of this customer was a fraud"""
        self.frauds.setdefault(customer, []).append(day)


def training_table(payments):
    """(X, y) from a list of past payments, replayed in order: each row knows only what was known at the time"""
    online, X = Online(), []
    news = deque(sorted(((p["known_day"], p["customer"], p["day"]) for p in payments if p["fraud"])))
    for p in payments:
        while news and news[0][0] <= p["day"]:
            _, customer, day = news.popleft()
            online.confirm(customer, day)
        X.append(online.compute(p))
    return np.array(X, float), np.array([p["fraud"] for p in payments]).astype(int)
