"""Training-serving skew

One definition for each feature, computed at the right moment.
https://futureintelligence.space/academy/paths/ml-engineer/training-serving-skew
"""
import numpy as np, pandas as pd

# Feature history: each row says from when a value was KNOWN (not when it happened)
history = pd.DataFrame({"user": [1, 1, 1, 2], "score": [10, 20, 90, 50],
                        "known_at": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-15", "2026-01-10"])})
events = pd.DataFrame({"user": [1, 1, 2, 2], "label": [0, 1, 0, 1],
                       "at": pd.to_datetime(["2026-01-20", "2026-03-01", "2026-01-05", "2026-03-01"])})

latest = events.merge(history.groupby("user").tail(1)[["user", "score"]], on="user")
as_of = pd.merge_asof(events.sort_values("at"), history.sort_values("known_at"),
                      left_on="at", right_on="known_at", by="user", direction="backward")
print("latest value (leaks the future):", latest.sort_values("at")["score"].tolist())
print("as of the event                :", as_of["score"].tolist())

# One definition, used by both the batch job and the API
def spend_ratio(amount: float, avg_30d: float | None) -> float:
    """Amount relative to the customer's habit. No history: neutral value 1."""
    return 1.0 if not avg_30d else round(amount / avg_30d, 4)

def reimplemented(amount, avg_30d):                 # what someone rewrote in the serving code
    return 0.0 if not avg_30d else float(int(amount / avg_30d))

rng = np.random.default_rng(0)
requests = [(float(a), None if rng.random() < .1 else float(m))
            for a, m in zip(rng.gamma(2, 40, 2000), rng.gamma(4, 20, 2000))]

def parity(offline, online, tol=1e-6):
    a = np.array([offline(*r) for r in requests]); b = np.array([online(*r) for r in requests])
    bad = np.abs(a - b) > tol
    i = int(bad.argmax())
    return f"{bad.mean():.1%} mismatched" + (f", e.g. input {requests[i]} -> offline {a[i]}, online {b[i]}" if bad.any() else "")

print("shared function:", parity(spend_ratio, spend_ratio))
print("rewritten one  :", parity(spend_ratio, reimplemented))
