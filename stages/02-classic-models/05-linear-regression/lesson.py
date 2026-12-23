"""Linear regression, seriously

The simplest model, regularisation and the art of reading residuals.
https://futureintelligence.space/academy/paths/ml-engineer/linear-regression
"""
import numpy as np
rng = np.random.default_rng(0)

n = 200
size = rng.uniform(40, 160, n)                          # square metres
size_ft = size * 10.76 + rng.normal(0, 1, n)            # same thing in other units: collinear
age = rng.uniform(0, 60, n)
price = 2.0 * size - 0.05 * (age - 30) ** 2 + 80 + rng.normal(0, 8, n)

def fit(X, y, ridge=0.0):
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd                                   # same scale, or the penalty is unfair
    w = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: (Xn - mu) / sd @ w + y.mean(), w

X = np.c_[size, size_ft, age]
tr, te = np.arange(n) < 150, np.arange(n) >= 150
rmse = lambda f, X: np.sqrt(((f(X[te]) - price[te]) ** 2).mean())

for r in (0.0, 5.0):
    f, w = fit(X[tr], price[tr], r)
    print(f"ridge={r}: weights {w.round(1)}  test error {rmse(f, X):.1f}")
print("baseline (always the mean):", np.sqrt(((price[tr].mean() - price[te]) ** 2).mean()).round(1))

res = price[tr] - f(X[tr])                              # do residuals still depend on age?
for lo in (0, 20, 40):
    m = (age[tr] >= lo) & (age[tr] < lo + 20)
    print(f"age {lo}-{lo + 20}: mean residual {res[m].mean():+.1f}")

X2 = np.c_[size, age, age ** 2]                         # the pattern says: add a square term
f2, _ = fit(X2[tr], price[tr], 1.0)
print("with the square term:", rmse(f2, X2).round(1))
