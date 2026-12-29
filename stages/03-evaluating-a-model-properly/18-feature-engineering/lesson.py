"""Feature engineering: giving the model the right questions

"200 euros" says little, "ten times the usual spend" says almost everything. You learn to build features that really help: ratios, dates, categories, averages over time and missing values.
https://futureintelligence.space/academy/paths/ml-engineer/feature-engineering
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

n = 6000
usual = rng.lognormal(3.5, 0.9, n)                         # what each customer normally spends
fraud = (rng.random(n) < 0.1).astype(int)
amount = usual * rng.lognormal(0, 0.4, n) * np.where(fraud, 4, 1)   # a thief spends 4 times as much
half = n // 2

def quality(*columns):                                     # learn on one half, test on the other
    X = np.column_stack(columns)
    X = (X - X[:half].mean(0)) / X[:half].std(0)
    model = LogisticRegression().fit(X[:half], fraud[:half])
    return roc_auc_score(fraud[half:], model.predict_proba(X[half:])[:, 1])

print(f"amount                    {quality(amount):.3f}")
print(f"amount and usual spend    {quality(amount, usual):.3f}")
print(f"amount / usual spend      {quality(amount / usual):.3f}")
print(f"logarithm of the ratio    {quality(np.log(amount / usual)):.3f}")

hours = np.array([23, 0, 12])
angle = 2 * np.pi * hours / 24
circle = np.column_stack([np.sin(angle), np.cos(angle)])
print("as numbers:   23 to 0 =", abs(hours[0] - hours[1]), "  23 to 12 =", abs(hours[0] - hours[2]))
far = lambda i, j: np.linalg.norm(circle[i] - circle[j]).round(2)
print("on the clock: 23 to 0 =", far(0, 1), "  23 to 12 =", far(0, 2))

day = pd.Series(pd.to_datetime(["2026-12-24", "2026-12-28"]))
print(pd.DataFrame({"weekday": day.dt.day_name(), "month": day.dt.month,
                    "days to Christmas": (pd.Timestamp("2026-12-25") - day).dt.days}))

print(pd.get_dummies(pd.Series(["Rome", "Milan", "Rome", "Turin"]), dtype=int))

shops = pd.DataFrame({"shop": rng.integers(0, 2000, n),    # 2,000 shops that have nothing to do
                      "y": rng.integers(0, 2, n)})         # with the answer: it is a coin flip
train, test = shops[:4000], shops[4000:]

def averages(keys, y, smooth=0):                           # average answer of each shop
    g = y.groupby(keys).agg(["sum", "count"])
    return (g["sum"] + smooth * y.mean()) / (g["count"] + smooth)

link = lambda a, b: np.corrcoef(a, b)[0, 1]
table = averages(train["shop"], train["y"])
known = train["shop"].map(table)
new = test["shop"].map(table).fillna(train["y"].mean())    # shops never seen: the general average
print(f"link with the answer: on training data {link(known, train['y']):.2f}, "
      f"on new data {link(new, test['y']):.2f}")

def out_of_fold(d, smooth=20, folds=5):
    result, fold = pd.Series(0.0, index=d.index), rng.integers(0, folds, len(d))
    for f in range(folds):
        rest = d[fold != f]                                # everyone else computes your average
        code = d["shop"][fold == f].map(averages(rest["shop"], rest["y"], smooth))
        result[fold == f] = code.fillna(rest["y"].mean())
    return result

print(f"done properly: training {link(out_of_fold(train), train['y']):.2f}")
for count in (1, 10, 200):
    print(f"shop with {count:3d} sales, all frauds: code {(count + 20 * 0.1) / (count + 20):.2f}")

tx = pd.DataFrame({"user": ["Ada", "Ada", "Ada", "Leo", "Leo"],
                   "day": pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-20",
                                          "2026-01-02", "2026-01-03"]),
                   "amount": [10, 30, 200, 5, 7]})
by_user = tx.set_index("day").groupby("user")["amount"]
tx["with today"] = by_user.rolling("30D").mean().to_numpy()
tx["only before"] = by_user.rolling("30D", closed="left").mean().to_numpy()
tx["ratio"] = (tx["amount"] / tx["only before"]).round(1)
print(tx)

income = rng.normal(30, 8, n)                              # thousands of euros
hidden = rng.random(n) < np.where(fraud, 0.6, 0.1)         # thieves often leave it blank
seen = np.where(hidden, np.nan, income)
filled = np.where(hidden, np.nanmedian(seen[:half]), seen) # the median, from the training half
print(f"filled with the median       {quality(filled):.3f}")
print(f"plus a column 'was missing'  {quality(filled, hidden):.3f}")
