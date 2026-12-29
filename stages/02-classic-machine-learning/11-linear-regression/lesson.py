"""Linear regression: predicting a number

How much is a flat worth? You build the simplest model there is from scratch, learn to read its errors and discover why it sometimes pays to hold it back.
https://futureintelligence.space/academy/paths/ml-engineer/linear-regression
"""
import numpy as np

size = np.array([40, 60, 70, 90, 120])                     # square metres
price = np.array([130, 135, 200, 200, 285])                # thousands of euros

dx, dy = size - size.mean(), price - price.mean()
slope = (dx * dy).sum() / (dx ** 2).sum()
intercept = price.mean() - slope * size.mean()
print(f"price = {intercept:.1f} + {slope:.2f} * size")
print("predictions", (intercept + slope * size).round(0))
print("errors     ", (price - intercept - slope * size).round(0))
print(f"a flat of 80 square metres: {intercept + slope * 80:.0f} thousand euros")

def mse(a, b):
    return ((price - a - b * size) ** 2).mean()            # a: intercept, b: slope

for a, b in [(100, 1.0), (30, 2.0), (30, 2.5), (intercept, slope)]:
    print(f"intercept {a:5.1f}, slope {b:.2f}: mean squared error {mse(a, b):7.1f}")

rng = np.random.default_rng(3)
n = 300
area = rng.uniform(35, 160, n)
age = rng.uniform(0, 80, n)                                # years since it was built
floor = rng.integers(0, 7, n)
value = 40 + 2.1 * area + 3 * floor + 0.045 * (age - 40) ** 2 + rng.normal(0, 12, n)

train, test = np.arange(n) < 200, np.arange(n) >= 200      # 200 flats to learn, 100 to check
rmse = lambda errors: np.sqrt((errors ** 2).mean())

def fit(X, y):
    Z = np.c_[np.ones(len(X)), X]                          # a column of ones gives the intercept
    return np.linalg.lstsq(Z, y, rcond=None)[0]

def predict(w, X): return w[0] + X @ w[1:]

X = np.c_[area, age, floor]
w = fit(X[train], value[train])
print("intercept, area, age, floor:", w.round(2))
print(f"always the mean: error {rmse(value[test] - value[train].mean()):.1f}")
err = rmse(value[test] - predict(w, X[test]))
r2 = 1 - err ** 2 / rmse(value[test] - value[train].mean()) ** 2
print(f"linear model:    error {err:.1f}, R2 {r2:.3f}")

residuals = value[train] - predict(w, X[train])
for low in (0, 16, 32, 48, 64):
    group = (age[train] >= low) & (age[train] < low + 16)
    print(f"age {low:2d}-{low + 16}: average error {residuals[group].mean():+6.1f}")

X2 = np.c_[area, age, floor, age ** 2]                     # one more column: the age squared
w2 = fit(X2[train], value[train])
print(f"with age squared: error {rmse(value[test] - predict(w2, X2[test])):.1f}")

def ridge(X, y, strength):
    mean, sd = X.mean(0), X.std(0)
    Z = (X - mean) / sd                                    # same scale for all columns
    A = Z.T @ Z + strength * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return w, lambda new: y.mean() + (new - mean) / sd @ w

feet = area * 10.76 + rng.normal(0, 3, n)                  # the same area, in square feet
twins = np.c_[area, feet]
for strength in (0, 5):
    print(f"strength {strength}")
    for k in range(3):                                     # three different groups of 40 flats
        rows = np.arange(40) + 40 * k
        w_, _ = ridge(twins[rows], value[rows], strength)
        print(f"   group {k + 1}: weights {w_.round(0)}")

few = np.arange(15)                                        # only 15 flats to learn from
centred = (area - 97) / 63                                 # between -1 and 1
powers = lambda d: np.stack([centred ** k for k in range(1, d + 1)], axis=1)
simple = 40 + 2.1 * area + rng.normal(0, 20, n)            # the truth is a straight line

for degree, strength in [(1, 0), (3, 0), (9, 0), (9, 1)]:
    P = powers(degree)
    _, f = ridge(P[few], simple[few], strength)
    known, new = rmse(simple[few] - f(P[few])), rmse(simple[test] - f(P[test]))
    print(f"degree {degree}, strength {strength}: "
          f"error on the 15 flats {known:4.1f}, on new ones {new:7.1f}")

def lasso(X, y, strength, rounds=200):
    Z, r = (X - X.mean(0)) / X.std(0), y - y.mean()
    w = np.zeros(Z.shape[1])
    for _ in range(rounds):
        for j in range(len(w)):                            # one weight at a time
            r += Z[:, j] * w[j]                            # errors without column j
            c = (Z[:, j] * r).mean()
            w[j] = np.sign(c) * max(abs(c) - strength, 0)  # small ones become exactly 0
            r -= Z[:, j] * w[j]
    return w

useless = rng.normal(size=(n, 8))                          # 8 columns of pure noise
many = np.c_[X2[:, :3], useless]
print("ridge", ridge(many[train], value[train], 5)[0].round(1))
print("lasso", lasso(many[train], value[train], 3).round(1))
