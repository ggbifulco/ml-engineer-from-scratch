"""Training-serving skew: when the model sees different data

In the notebook the model is great, in production it gets things wrong. The model is the same: the numbers it receives have changed. You learn where the differences come from and how to find them in a day.
https://futureintelligence.space/academy/paths/ml-engineer/training-serving-skew
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

n = 8000
usual = rng.lognormal(3.5, 0.8, n)                         # what each customer normally spends
fraud = (rng.random(n) < 0.1).astype(int)
amount = usual * rng.lognormal(0, 0.4, n) * np.where(fraud, 3, 1)

def in_training(amount, usual): return np.log(amount / usual)
def in_the_app(amount, usual): return np.log(amount / (usual * 100))   # someone stored cents

half = n // 2
model = LogisticRegression().fit(in_training(amount, usual)[:half, None], fraud[:half])
for name, feature in {"as in training": in_training, "as in the app": in_the_app}.items():
    p = model.predict_proba(feature(amount, usual)[half:, None])[:, 1]
    print(f"{name}: AUC {roc_auc_score(fraud[half:], p):.3f}, "
          f"frauds blocked {(p[fraud[half:] == 1] > 0.3).mean():.0%}")

history = pd.DataFrame({                                   # how the credit limit changed
    "user": ["Ada", "Ada", "Ada", "Leo"],
    "limit": [1000, 2000, 9000, 500],
    "known_at": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-15", "2026-01-10"])})
events = pd.DataFrame({
    "user": ["Ada", "Ada", "Leo", "Leo"],
    "at": pd.to_datetime(["2026-01-20", "2026-03-01", "2026-01-05", "2026-03-01"])})

today = history.groupby("user")["limit"].last()
right = pd.merge_asof(events.sort_values("at"), history.sort_values("known_at"),
                      left_on="at", right_on="known_at", by="user")
right["today's value"] = right["user"].map(today)
print(right[["user", "at", "limit", "today's value"]].to_string(index=False))

transfers = pd.DataFrame({
    "happened": pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04"]),
    "loaded": pd.to_datetime(["2026-03-02", "2026-03-05", "2026-03-06"]),   # when we got to know
    "euros": [100, 700, 50]})
now = pd.Timestamp("2026-03-04 12:00")
print("by date of the event:", transfers.loc[transfers["happened"] <= now, "euros"].sum())
print("by what we knew:     ", transfers.loc[transfers["loaded"] <= now, "euros"].sum())

hours = 24 * 2000                                          # 2,000 days of a shop, hour by hour
level = np.zeros(hours)                                    # how busy it is, compared with usual
for h in range(1, hours):
    level[h] = 0.95 * level[h - 1] + rng.normal(0, 0.31)   # it changes within a day
sold_out = (rng.random(hours) < 1 / (1 + np.exp(-2 * level))).astype(int)
fresh = level                                              # what the notebook sees
nightly = level[(np.arange(hours) // 24) * 24]             # what the app sees: frozen at midnight

cut = 24 * 1200
def result(train_on, use):
    m = LogisticRegression().fit(train_on[:cut, None], sold_out[:cut])
    p, truth = m.predict_proba(use[cut:, None])[:, 1], sold_out[cut:]
    sure = p > np.quantile(p, 0.8)                         # the fifth with the highest risk
    return roc_auc_score(truth, p), p[sure].mean(), truth[sure].mean()

print("training  use       AUC    it says  it happens")
for train_name, train_on, use_name, use in (("fresh", fresh, "fresh", fresh),
                                            ("fresh", fresh, "nightly", nightly),
                                            ("nightly", nightly, "nightly", nightly)):
    auc, says, happens = result(train_on, use)
    print(f"{train_name:8s}  {use_name:8s}  {auc:.2f}  {says:7.0%}  {happens:10.0%}")

def spend_ratio(amount, average):                          # one definition, used by everybody
    """Payment divided by the customer's usual spend. No history: 1, a neutral value."""
    if average is None or not average > 0:                 # None, 0 and NaN all end here
        return 1.0
    return round(amount / average, 4)

table = pd.DataFrame({"amount": [200, 30, 50], "average": [20, 60, np.nan]})
table["ratio"] = [spend_ratio(a, m) for a, m in zip(table["amount"], table["average"])]
print(table)                                               # the night job, on the whole table
print("the app, one customer:", spend_ratio(200, 20), spend_ratio(50, None))

def rewritten(amount, average, country):                   # what another team wrote in the app
    if not average: return 0.0                             # 1. another value for new customers
    ratio = amount / average
    return float(int(ratio)) if country == "FR" else ratio # 2. a rounding, in one country

log = []                                                   # what the app really used
for i in range(3000):
    paid, country = float(rng.gamma(2, 40)), rng.choice(["IT", "FR", "DE"])
    average = None if rng.random() < 0.08 else float(rng.gamma(4, 20))
    log.append({"id": i, "amount": paid, "average": average, "country": country,
                "online": rewritten(paid, average, country)})
log = pd.DataFrame(log)
log["offline"] = [spend_ratio(a, None if pd.isna(m) else m)
                  for a, m in zip(log["amount"], log["average"])]
log["different"] = (log["online"] - log["offline"]).abs() > 1e-3
print(f"different: {log['different'].mean():.1%} of the requests")

log["history"] = np.where(log["average"].isna(), "new customer", "known")
print(log.groupby(["country", "history"])["different"].mean().unstack().map("{:.0%}".format))
example = log[log["different"]].groupby("history").first()
print(example[["country", "amount", "average", "online", "offline"]].round(2).to_string())
