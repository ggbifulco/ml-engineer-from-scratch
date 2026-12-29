"""Causal inference: measuring an effect without an A/B test

Those who receive the coupon spend more. But is it thanks to the coupon? You learn to tell cause from correlation when you cannot run an experiment, with four methods, the checks that disprove them and their limits.
https://futureintelligence.space/academy/paths/ml-engineer/causal-inference
"""
import numpy as np

rng = np.random.default_rng(0)
n = 40_000
loyal = rng.random(n) < 0.4                                      # loyal customers buy more anyway
coupon = rng.random(n) < np.where(loyal, 0.7, 0.2)               # and marketing sends them coupons
spend = 30 + 25 * loyal + 4 * coupon + rng.normal(0, 12, n)      # the truth: a coupon adds 4 euros

def difference(y, t): return y[t].mean() - y[~t].mean()

print(f"with a coupon {spend[coupon].mean():.1f}, without {spend[~coupon].mean():.1f}: "
      f"difference {difference(spend, coupon):.1f} euros")
by_lot = rng.random(n) < 0.5                                     # the same month, with a draw
spend_lot = 30 + 25 * loyal + 4 * by_lot + rng.normal(0, 12, n)
print(f"with an A/B test: {difference(spend_lot, by_lot):.1f}")

def adjusted(y, t, group):
    """Compare like with like inside each group, then average the groups"""
    out = 0.0
    for g in np.unique(group):
        here = group == g; d = difference(y[here], t[here]); out += d * here.mean()
        print(f"  group {g}: {d:+.1f} euros, {here.mean():.0%} of customers")
    return out

print(f"adjusted: {adjusted(spend, coupon, loyal.astype(int)):.1f}")

visits = rng.poisson(np.clip(2 + 2 * coupon + 0.1 * spend, 0, None))   # a consequence
print("looking inside groups with the same number of visits:")
many = (visits > np.median(visits)).astype(int)
print(f"wrong adjustment: {adjusted(spend, coupon, 2 * loyal + many):.1f}")

from sklearn.linear_model import LinearRegression, LogisticRegression

age = rng.uniform(18, 80, n); past = rng.gamma(2, 20, n)         # now the reasons are continuous
p_true = 1 / (1 + np.exp(-(-2.5 + 0.03 * age + 0.02 * past)))
t = rng.random(n) < p_true
y = 10 + 0.2 * age + 0.5 * past + 4 * t + rng.normal(0, 12, n)
X = np.c_[age, past]

p = LogisticRegression().fit(X / 50, t).predict_proba(X / 50)[:, 1]   # chance of a coupon
print(f"scores between {p.min():.2f} and {p.max():.2f}")

def weighted(y, t, p):
    """Whoever was unlikely to be where they are speaks for many: they get more weight"""
    a, b = t / p, ~t / (1 - p); return (a * y).sum() / a.sum() - (b * y).sum() / b.sum()

def twice_safe(y, t, p, X):
    """A prediction plus a correction: right if either the prediction or the score is right"""
    m1, m0 = (LinearRegression().fit(X[g], y[g]).predict(X) for g in (t, ~t))
    return np.mean(m1 - m0 + t * (y - m1) / p - ~t * (y - m0) / (1 - p))

print(f"plain {difference(y, t):.1f}, weighted {weighted(y, t, p):.1f}, "
      f"twice safe {twice_safe(y, t, p, X):.1f}")
p_age = LogisticRegression().fit(X[:, :1] / 50, t).predict_proba(X[:, :1] / 50)[:, 1]
print(f"if nobody wrote down past spending: {twice_safe(y, t, p_age, X[:, :1]):.1f}")

months = np.arange(12); start = 6
north = 100 + 2 * months + rng.normal(0, 0.5, 12) + 7 * (months >= start)    # new app in the north
south = 80 + 2 * months + rng.normal(0, 0.5, 12)                             # growing as well
before, after = months < start, months >= start
print(f"north, after minus before: {north[after].mean() - north[before].mean():.1f}")
print(f"north minus south, after:  {north[after].mean() - south[after].mean():.1f}")
gap = north - south
print(f"difference of differences: {gap[after].mean() - gap[before].mean():.1f}")
print(f"check, inside the months before: {gap[3:6].mean() - gap[:3].mean():+.1f}")

points = rng.uniform(0, 100, 8000)                               # from 60 points on: free delivery
free = points >= 60
orders = 2 + 0.05 * points + 1.5 * free + rng.normal(0, 1.5, 8000)

def jump(x, y, cut, width):
    """Two lines, one on each side of the cut. How far apart are they exactly there?"""
    near = np.abs(x - cut) < width; a, b = near & (x < cut), near & (x >= cut)
    left, right = (np.polyfit(x[s] - cut, y[s], 1)[1] for s in (a, b)); return right - left

print(f"everyone: {difference(orders, free):.1f}")
print("near the cut:", {w: f"{jump(points, orders, 60, w):.1f}" for w in (5, 10, 20)})
print("cuts that do not exist:", {c: f"{jump(points, orders, c, 10):.1f}" for c in (30, 45, 80)})

from sklearn.ensemble import GradientBoostingRegressor

m = 12_000; age = rng.uniform(18, 80, m); past = rng.gamma(2, 20, m); Z = np.c_[age, past]
t = rng.random(m) < 0.5                                          # a real experiment
gain = np.where(age < 35, 9.0, 0.0) - 3.0 * (past > 60)          # it works on the young only
bought = 10 + 0.5 * past + gain * t + rng.normal(0, 10, m)
tr, te = slice(0, 8000), slice(8000, None)
fit = lambda g: GradientBoostingRegressor(max_depth=2, n_estimators=80, random_state=0).fit(
    Z[tr][g], bought[tr][g])
guess = fit(t[tr]).predict(Z[te]) - fit(~t[tr]).predict(Z[te])   # with minus without

def profit(send, price=2.0): return np.where(send, gain[te] - price, 0).sum()

best = guess > 2.0; most = past[te] >= np.quantile(past[te], 1 - best.mean())
for name, send in (("everyone", np.full(4000, True)), ("those who spend most", most),
                   ("those it changes", best)):
    print(f"coupon to {name:21} {send.mean():4.0%} of people, {profit(send):+8,.0f} euros")
