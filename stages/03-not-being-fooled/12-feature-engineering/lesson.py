"""Building features that matter

Categories, dates, aggregates and target encoding without cheating.
https://futureintelligence.space/academy/paths/ml-engineer/feature-engineering
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

n = 6000
df = pd.DataFrame({"shop": rng.integers(0, 2000, n), "y": rng.integers(0, 2, n)})   # pure noise
train, test = df[:4000].copy(), df[4000:].copy()

def encode(keys, y, on, smooth):
    prior, g = y.mean(), y.groupby(keys).agg(["sum", "count"])
    table = (g["sum"] + smooth * prior) / (g["count"] + smooth)     # few examples: stay near the prior
    return on.map(table).fillna(prior)                             # unseen category: the prior

def out_of_fold(d, smooth=20, k=5):
    out, fold = pd.Series(index=d.index, dtype=float), rng.integers(0, k, len(d))
    for f in range(k):
        rest = d[fold != f]
        out[fold == f] = encode(rest["shop"], rest["y"], d["shop"][fold == f], smooth)
    return out

corr = lambda a, b: np.corrcoef(a, b)[0, 1]
naive_tr = encode(train["shop"], train["y"], train["shop"], 0)
naive_te = encode(train["shop"], train["y"], test["shop"], 0)
print(f"naive      : correlation in training {corr(naive_tr, train['y']):+.2f}, on new data {corr(naive_te, test['y']):+.2f}")
print(f"out of fold: correlation in training {corr(out_of_fold(train), train['y']):+.2f}")

# Point-in-time aggregate: only the past, never the current row
tx = pd.DataFrame({"user": [1, 1, 1, 2, 2], "day": pd.to_datetime(
    ["2026-01-01", "2026-01-05", "2026-01-20", "2026-01-02", "2026-01-03"]), "amount": [10, 30, 200, 5, 7.]})
tx = tx.sort_values(["user", "day"])
past = tx.set_index("day").groupby("user")["amount"].rolling("30D", closed="left").mean()
tx["usual"] = past.to_numpy()
tx["ratio"] = tx["amount"] / tx["usual"]
print(tx)

hour = np.array([23, 0, 12]); circle = np.c_[np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
print("distance 23h-0h %.2f, 23h-12h %.2f" % (np.linalg.norm(circle[0] - circle[1]), np.linalg.norm(circle[0] - circle[2])))
