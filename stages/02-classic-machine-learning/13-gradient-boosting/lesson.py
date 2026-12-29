"""Decision trees, random forests and gradient boosting

A series of yes-or-no questions, repeated hundreds of times: it is the method to beat when the data sit in a table. You build it from scratch, one tree at a time.
https://futureintelligence.space/academy/paths/ml-engineer/gradient-boosting
"""
import numpy as np

income = np.array([12, 15, 18, 24, 30, 45])                # thousands of euros a year
spend = np.array([10, 12, 11, 30, 32, 34])                 # euros a month in the shop

def spread(y): return ((y - y.mean()) ** 2).sum()          # squared distance from the group's mean

print(f"no question: spread {spread(spend):.0f}")
for t in (income[1:] + income[:-1]) / 2:                   # halfway between neighbours
    left, right = spend[income <= t], spend[income > t]
    print(f"income up to {t:4.1f}? spread {spread(left):5.1f} + {spread(right):5.1f}"
          f" = {spread(left) + spread(right):5.1f}")

def best_split(X, y, min_leaf):
    best = (spread(y) - 1e-9, None, None)                  # a split must beat no split
    n = len(y)
    left_n = np.arange(1, n)                               # how many rows go to the left
    for j in range(X.shape[1]):
        order = X[:, j].argsort()
        x, s = X[order, j], y[order]
        sums, squares = s.cumsum(), (s ** 2).cumsum()      # running totals: no need to recompute
        left = squares[:-1] - sums[:-1] ** 2 / left_n
        right = squares[-1] - squares[:-1] - (sums[-1] - sums[:-1]) ** 2 / (n - left_n)
        allowed = (x[1:] > x[:-1]) & (left_n >= min_leaf) & (n - left_n >= min_leaf)
        total = np.where(allowed, left + right, np.inf)
        i = total.argmin()
        if total[i] < best[0]:
            best = (total[i], j, (x[i] + x[i + 1]) / 2)
    return best[1], best[2]

def grow(X, y, depth, min_leaf=5):
    column = None
    if depth and len(y) >= 2 * min_leaf:                   # may we still ask a question?
        column, threshold = best_split(X, y, min_leaf)
    if column is None:
        return y.mean()                                    # a leaf: the answer is an average
    left = X[:, column] <= threshold
    return (column, threshold, grow(X[left], y[left], depth - 1, min_leaf),
            grow(X[~left], y[~left], depth - 1, min_leaf))

def predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    column, threshold, yes, no = tree
    left = X[:, column] <= threshold
    out = np.empty(len(X))
    out[left], out[~left] = predict(yes, X[left]), predict(no, X[~left])
    return out

column, threshold, yes, no = grow(income[:, None], spend, depth=1, min_leaf=1)
print(f"column {column}, threshold {threshold}: if yes {yes}, if no {no}")

rng = np.random.default_rng(0)
n = 3000
X = rng.uniform(-3, 3, (n, 5))                             # five columns, only three matter
y = 2 * np.sin(X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + rng.normal(0, 0.3, n)
tr, va, te = slice(0, 2000), slice(2000, 2500), slice(2500, None)
rmse = lambda p, part: np.sqrt(((p - y[part]) ** 2).mean())

for depth in (1, 3, 6, 9, 14):
    tree = grow(X[tr], y[tr], depth, min_leaf=1)
    print(f"depth {depth:2d}: error on training {rmse(predict(tree, X[tr]), tr):.3f}, "
          f"on validation {rmse(predict(tree, X[va]), va):.3f}")

def forest(X, y, trees=60, depth=12):
    grown = []
    for _ in range(trees):
        rows = rng.integers(0, len(y), len(y))             # a bootstrap sample
        grown.append(grow(X[rows], y[rows], depth, min_leaf=2))
    return lambda new: np.mean([predict(t, new) for t in grown], axis=0)

one = grow(X[tr], y[tr], 12, min_leaf=2)
many = forest(X[tr], y[tr])
print(f"one deep tree  {rmse(predict(one, X[va]), va):.3f}")
print(f"sixty averaged {rmse(many(X[va]), va):.3f}")

def boost(X, y, Xv, yv, rate=0.1, depth=3, max_trees=600, patience=25):
    base = y.mean()                                        # first guess: the mean for everybody
    p, pv = np.full(len(y), base), np.full(len(yv), base)
    trees, curve = [], []
    for _ in range(max_trees):
        tree = grow(X, y - p, depth, min_leaf=10)          # learn what is still wrong
        trees.append(tree)
        p += rate * predict(tree, X)
        pv += rate * predict(tree, Xv)
        curve.append((np.sqrt(((y - p) ** 2).mean()), np.sqrt(((yv - pv) ** 2).mean())))
        best = int(np.argmin([v for _, v in curve]))
        if len(trees) - 1 - best >= patience:              # no progress for a while: stop
            break
    trees = trees[:best + 1]
    return lambda new: base + rate * sum(predict(t, new) for t in trees), curve

model, curve = boost(X[tr], y[tr], X[va], y[va])
for k in (1, 10, 50, len(curve)):
    print(f"{k:3d} trees: training {curve[k - 1][0]:.3f}, validation {curve[k - 1][1]:.3f}")

Z = np.c_[np.ones(n), X]
line = Z @ np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0]
small = grow(X[tr], y[tr], 6, min_leaf=5)
print(f"linear regression {rmse(line[te], te):.3f}")
print(f"one tree          {rmse(predict(small, X[te]), te):.3f}")
print(f"random forest     {rmse(many(X[te]), te):.3f}")
print(f"boosting          {rmse(model(X[te]), te):.3f}   (nobody can go below 0.300)")

for j in range(5):                                         # shuffle one column at a time
    mixed = X[te].copy()
    mixed[:, j] = rng.permutation(mixed[:, j])
    print(f"column {j}: the error goes up by {rmse(model(mixed), te) - rmse(model(X[te]), te):.3f}")

months = np.arange(48)[:, None].astype(float)
sales = 100 + 5 * months[:, 0] + rng.normal(0, 6, 48)      # it grows by 5 every month
known = slice(0, 36)
trend, _ = boost(months[known], sales[known], months[known], sales[known], max_trees=100)
print("real sales   ", sales[[30, 35, 40, 47]].round(0))
print("the trees say", trend(months[[30, 35, 40, 47]]).round(0))
