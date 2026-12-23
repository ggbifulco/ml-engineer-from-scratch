[ML Engineer from scratch](../../../README.md) / [Classic models](../README.md)

# Linear regression, seriously

The simplest model, regularisation and the art of reading residuals.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/05-linear-regression/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/linear-regression)

## Why you need it

It is the first model to try and often the last you need. It trains in an instant, can be explained to anyone and gives you a reference point: if a million-parameter network beats it by 1%, you know what that complexity is really worth.

## How it works

The prediction is a weighted sum: `ŷ = Xw + b`. We look for weights minimising mean squared error. An exact solution exists, *least squares*, which geometrically is the projection of the data onto the space of features.

**Regularisation** adds a cost to large weights. Ridge penalises squares and stabilises the solution, lasso penalises absolute values and zeroes what is not needed.

**Residuals** (`y - ŷ`) are the most instructive part: if they contain a shape, the model missed something. A curve means a non-linear relation, a fan means error growing with the value.

## Build it

Two nearly equal features make the least-squares weights absurd. Ridge makes them readable again, and the residuals reveal a missing term: that is what halves the error.

```python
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
```

Run it: `python learn.py run 5`. On a laptop CPU it prints (times will differ):

```text
ridge=0.0: weights [ 383.2 -310.2   -2.8]  test error 18.0
ridge=5.0: weights [35.9 35.8 -2.6]  test error 17.9
baseline (always the mean): 74.4
age 0-20: mean residual -8.7
age 20-40: mean residual +11.2
age 40-60: mean residual -6.0
with the square term: 9.7
```

## In production

Always keep two references in your report: the mean (or last value, for time series) and linear regression. For quantities that grow proportionally, such as prices, try predicting the logarithm. If you must communicate uncertainty, quantile regression directly estimates "in 90% of cases it will be below X".

## Where it breaks

- **Coefficients read as causes.** Umbrellas do not cause rain. With correlated features even the sign can mislead.
- **Extrapolating.** Outside the range seen in training the line goes on for ever, reality does not.
- **Outliers.** Squared error gives one absurd value the power to shift everything. Try the Huber loss.

## Exercise: Choose ridge for free

Leave-one-out validation sounds like fitting `n` models. For ridge it takes one: each left-out error is the ordinary residual divided by `1 - h`, where `h` says how much a point pulls the line towards itself. Use it to choose the penalty.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 5
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

On a public housing dataset build a linear model guided only by residuals: each added feature must come from a plot. **Done when** you beat the initial version by at least 20% and can narrate every step.

## Check your understanding

**1. Two nearly identical features give huge coefficients of opposite sign. Remedy?**

- **A.** Ridge regularisation, or drop one
- **B.** More epochs
- **C.** A deeper network

<details>
<summary>Answer</summary>

**A.** The data cannot say how to split the credit: ridge prefers the small solution.

</details>

**2. Lasso differs from ridge because…**

- **A.** it is always more accurate
- **B.** it drives some coefficients exactly to zero
- **C.** it needs no scaling

<details>
<summary>Answer</summary>

**B.** The absolute-value penalty selects features.

</details>

## Go deeper

- [An Introduction to Statistical Learning (free book)](https://www.statlearning.com/)
- [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html)

---

[← 4. Gradients and autodiff from scratch](../../01-hands-on-maths/04-gradients-autodiff/README.md) &nbsp;·&nbsp; [6. Logistic regression and decision thresholds →](../06-logistic-regression/README.md)
