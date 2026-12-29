"""Anomaly detection: finding what should not be there

A pump breaks down twice a year, so there are hardly any faults to show a model. You learn to recognise the odd by knowing the normal well: robust thresholds, Mahalanobis, isolation forest, LOF and autoencoder, all tested on the same four faults.
https://futureintelligence.space/academy/paths/ml-engineer/anomaly-detection
"""
import numpy as np
rng = np.random.default_rng(0)

vibration = np.array([2.1, 2.3, 1.9, 2.2, 2.0, 2.4, 2.1, 2.2, 9.5, 9.8])   # mm/s, last two: broken
def z_score(x): return (x - x.mean()) / x.std()
def robust_z(x):                                           # median and MAD instead of mean and std
    middle = np.median(x)
    return 0.6745 * (x - middle) / np.median(np.abs(x - middle))

print("mean", vibration.mean().round(2), " standard deviation", vibration.std().round(2))
print("z-score  ", z_score(vibration).round(1))
print("robust z ", robust_z(vibration).round(1))

def pump(hours):
    """Speed (thousand rpm) and power (kW), which grows with the cube. Slow at night."""
    day = rng.random(hours) < 0.7
    speed = np.where(day, rng.normal(2.8, 0.12, hours), rng.normal(1.4, 0.12, hours))
    return np.c_[speed, 0.5 * speed ** 3 + rng.normal(0, 0.35, hours)]

X, check = pump(2000), pump(1000)                          # normal hours: to learn, to set limits
faults = np.array([[2.8, 14.5], [1.5, 5.0], [2.9, 9.0], [2.1, 4.6]])
names = ["blocked", "leak", "air inside", "between speeds"]

def report(method, score):                                 # 1.0 = the limit passed by 1 hour in 100
    limit = np.quantile(score(check), 0.99)
    print(f"{method:22s}", *[f"{n} {v / limit:.1f}" + ("* " if v > limit else "  ")
                             for n, v in zip(names, score(faults))])

mean, std, C_inv = X.mean(0), X.std(0), np.linalg.inv(np.cov(X.T))
def one_at_a_time(A): return np.abs((A - mean) / std).max(1)             # the worst column
def mahalanobis(A): return np.sqrt(np.einsum("ij,jk,ik->i", A - mean, C_inv, A - mean))

report("one column at a time", one_at_a_time)
report("Mahalanobis", mahalanobis)

def c(n):                                                  # average path in a tree with n points
    return 2 * (np.log(n - 1) + 0.5772) - 2 * (n - 1) / n if n > 2 else float(n == 2)

def grow(A, depth, limit):
    if depth == limit or len(A) < 2: return len(A)         # a leaf: how many points are left
    j = rng.integers(A.shape[1])                           # a random column...
    cut = rng.uniform(A[:, j].min(), A[:, j].max())        # ...cut at a random place
    left = A[:, j] < cut
    return j, cut, grow(A[left], depth + 1, limit), grow(A[~left], depth + 1, limit)

def path(tree, x, depth=0):                                # how many cuts to be left alone
    if not isinstance(tree, tuple): return depth + c(tree)
    j, cut, left, right = tree
    return path(left if x[j] < cut else right, x, depth + 1)

def isolation_forest(X, trees=200, sample=256):
    limit = int(np.ceil(np.log2(sample)))
    forest = [grow(X[rng.choice(len(X), sample, replace=False)], 0, limit) for _ in range(trees)]
    def score(A):
        paths = np.array([[path(tree, x) for tree in forest] for x in A])
        return 2 ** (-paths.mean(1) / c(sample))
    return score

report("isolation forest", isolation_forest(X))
excess = lambda A: np.c_[A[:, 0], A[:, 1] - 0.5 * A[:, 0] ** 3]          # measured minus expected
smarter = isolation_forest(excess(np.r_[X, faults]))       # and the faults are among the data
report("  on speed and excess", lambda A: smarter(excess(A)))

def lof(X, k=30):
    """Local outlier factor: how much emptier it is around me than around my neighbours"""
    Z = (X - mean) / std
    def nearest(A, skip):                                  # skip=1: do not count the point itself
        d = np.sqrt(((A[:, None] - Z[None]) ** 2).sum(-1))
        i = np.argsort(d, axis=1)[:, skip:k + skip]
        return i, np.take_along_axis(d, i, axis=1)
    _, d = nearest(Z, 1)
    reach = d[:, -1]                                       # how far each point's k-th neighbour is
    def density(i, d): return 1 / np.maximum(d, reach[i]).mean(1)
    crowd = density(*nearest(Z, 1))
    def score(A):
        i, d = nearest((A - mean) / std, 0)
        return crowd[i].mean(1) / density(i, d)
    return score

report("LOF", lof(X))

from sklearn.neural_network import MLPRegressor

def rebuild_error(layers, shape):
    Z = lambda A: (A - mean) / std
    net = MLPRegressor(hidden_layer_sizes=layers, activation=shape, solver="lbfgs",
                       max_iter=3000, random_state=0)
    net.fit(Z(X), Z(X))                                    # the answer is the input itself
    return lambda A: ((net.predict(Z(A)) - Z(A)) ** 2).sum(1)

report("straight, like PCA", rebuild_error((1,), "identity"))
report("autoencoder", rebuild_error((16, 1, 16), "tanh"))

hours = np.arange(24 * 60)                                 # sixty days, one value an hour
daily = 45 + 12 * np.sin(2 * np.pi * (hours % 24 - 9) / 24)              # degrees: hot by day
temp = daily + rng.normal(0, 1.0, len(hours))
temp[24 * 50 + 3] = 50                                     # at 3 in the morning, as warm as at 10
temp[24 * 55:24 * 55 + 12] = temp[24 * 55]                 # the sensor is stuck for 12 hours

table = temp.reshape(60, 24)
residual = (table - np.median(table[:45], axis=0)).ravel()               # same hour, past days
width = 1.4826 * np.median(np.abs(residual[:24 * 45]))     # the MAD, on the scale of a deviation
moving = np.array([temp[max(0, t - 5):t + 1].std() for t in hours])      # how much, in six hours
unusual = np.flatnonzero(np.abs(residual) > 5 * width)
still = np.flatnonzero((moving < 0.1) & (hours > 5))
print("plain z-score above 3  ", np.flatnonzero(np.abs(z_score(temp)) > 3))
print("far from the usual hour", unusual)
print("sensor too still       ", still)

n, broken = 100_000, 100                                   # one fault every thousand hours
truth = np.r_[np.ones(broken), np.zeros(n - broken)]
score = np.r_[rng.normal(3.2, 1.0, broken), rng.normal(0, 1.0, n - broken)]   # a good detector
order = np.argsort(-score)
print("alarms a day   threshold   real among alarms   faults found")
for per_day in (0.1, 0.5, 2, 10):
    k = int(per_day * n / 24)
    found = truth[order[:k]].sum()
    print(f"{per_day:12} {score[order[k]]:11.2f} {found / k:19.0%} {found / broken:14.0%}")

def incidents(alarms, gap=6):
    """Joins alarms less than `gap` hours apart: one phone call, not twelve"""
    out = []
    for t in alarms:
        if out and t - out[-1][1] < gap: out[-1][1] = t
        else: out.append([t, t])
    return out

alarms = np.union1d(unusual, still)
for start, end in incidents(alarms):
    print(f"day {start // 24}, from {start % 24}:00 to {end % 24}:00, alarms: {end - start + 1}")
