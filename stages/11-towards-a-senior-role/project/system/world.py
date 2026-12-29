"""The outside world: a card company with 300 customers, some of them robbed.

Do not change this file. A payment is a dict: customer, day (with decimals), cents, foreign, fraud, known_day.
known_day is when the company finds out: the customer notices, calls, and it takes from 5 to 30 days.
"""
import numpy as np

DAYS, CHANGE = 330, 230  # from day CHANGE people travel more and more: foreign payments grow slowly


def payments(seed=0, customers=300, days=DAYS):
    rng = np.random.default_rng(seed)
    usual = np.exp(rng.normal(3.4, 0.7, customers))  # euros
    n = rng.poisson(80 * days)
    day = np.sort(rng.uniform(0, days, n))
    who = rng.integers(0, customers, n)
    foreign_share = 0.06 + 0.45 * np.clip((day - CHANGE) / 80, 0, 1)
    rows = [dict(customer=int(c), day=float(d), cents=int(100 * usual[c] * np.exp(rng.normal(0, 0.6))) + 50,
                 foreign=bool(rng.random() < s), fraud=False, known_day=np.inf) for c, d, s in zip(who, day, foreign_share)]
    for _ in range(int(days * 1.0)):  # a stolen card is used a few times in a few hours, then it is blocked
        c, start = int(rng.integers(customers)), rng.uniform(0, days)
        found = start + rng.uniform(5, 30)
        for _ in range(rng.integers(1, 6)):
            rows.append(dict(customer=c, day=float(start + rng.uniform(0, 0.4)), cents=int(100 * usual[c] * np.exp(rng.normal(0.75, 0.8))) + 50,
                             foreign=bool(rng.random() < 0.35), fraud=True, known_day=float(found)))
    return sorted(rows, key=lambda r: r["day"])


def cost(blocked, fraud, cents):
    """Euros. A fraud that goes through costs its amount plus 15 of paperwork; a good customer blocked costs 6"""
    blocked, fraud = np.asarray(blocked, bool), np.asarray(fraud, bool)
    euros = np.asarray(cents) / 100
    return float((euros[fraud & ~blocked] + 15).sum() + 6 * (~fraud & blocked).sum())
