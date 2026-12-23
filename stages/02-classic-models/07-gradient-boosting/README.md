[ML Engineer from scratch](../../../README.md) / [Classic models](../README.md)

# Trees and gradient boosting

Each tree corrects the last: the method to beat on tabular data.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 85 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/07-gradient-boosting/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/gradient-boosting)

## Why you need it

Most business data lives in tables, with mixed columns, gaps and different scales. Here gradient boosting remains the first serious choice: it does not need normalisation, tolerates missing values and finds thresholds and interactions on its own.

## How it works

A **decision tree** splits data with two-way questions ("income below 20,000?") choosing each time the one that makes both groups most uniform. Alone it is unstable: slightly different data gives a different tree.

Two remedies:
- **Random forest**: many deep trees on random samples, then the average.
- **Gradient boosting**: small trees in a row. Each learns the **residuals** left by the previous ones, more precisely the gradient of the loss, and contributes with a reduced weight, the learning rate.

So boosting is gradient descent in which each step is a tree instead of a weight update.

## Build it

A tree and boosting written from scratch, with early stopping on a validation set.

```python
import numpy as np
rng = np.random.default_rng(0)

class Tree:
    def __init__(self, depth=3, min_leaf=10): self.depth, self.min_leaf = depth, min_leaf

    def fit(self, X, y): self.root = self._grow(X, y, self.depth); return self

    def _grow(self, X, y, depth):
        best = (((y - y.mean()) ** 2).sum() - 1e-9, None, None)
        if depth > 0:
            for j in range(X.shape[1]):
                o = X[:, j].argsort(); xs, ys = X[o, j], y[o]
                n = len(y); k = np.arange(1, n)                       # left size for every split
                cs, cs2 = ys.cumsum(), (ys ** 2).cumsum()
                left = cs2[:-1] - cs[:-1] ** 2 / k                    # squared error in O(1) per split
                right = (cs2[-1] - cs2[:-1]) - (cs[-1] - cs[:-1]) ** 2 / (n - k)
                ok = (xs[1:] > xs[:-1]) & (k >= self.min_leaf) & (n - k >= self.min_leaf)
                if ok.any():
                    e = np.where(ok, left + right, np.inf); i = e.argmin()
                    if e[i] < best[0]: best = (e[i], j, (xs[i] + xs[i + 1]) / 2)
        if best[1] is None: return y.mean()
        _, j, t = best; m = X[:, j] <= t
        return j, t, self._grow(X[m], y[m], depth - 1), self._grow(X[~m], y[~m], depth - 1)

    def predict(self, X):
        def walk(node, idx, out):
            if not isinstance(node, tuple): out[idx] = node; return
            j, t, l, r = node; m = X[idx, j] <= t
            walk(l, idx[m], out); walk(r, idx[~m], out)
        out = np.empty(len(X)); walk(self.root, np.arange(len(X)), out); return out

def boost(X, y, Xv, yv, lr=0.1, max_trees=500, patience=20):
    base = y.mean(); trees = []; p, pv = np.full(len(y), base), np.full(len(yv), base)
    best, best_n = np.inf, 0
    for _ in range(max_trees):
        t = Tree().fit(X, y - p)                                      # learn what is still wrong
        trees.append(t); p += lr * t.predict(X); pv += lr * t.predict(Xv)
        err = ((yv - pv) ** 2).mean()
        if err < best: best, best_n = err, len(trees)
        elif len(trees) - best_n >= patience: break                   # early stopping
    trees = trees[:best_n]
    return lambda Z: base + lr * sum(t.predict(Z) for t in trees), best_n

X = rng.uniform(-3, 3, (3000, 5))                                     # only 3 of 5 features matter
y = np.sin(X[:, 0]) * 2 + (X[:, 1] > 0) * X[:, 2] + rng.normal(0, 0.3, 3000)
tr, va, te = slice(0, 2000), slice(2000, 2500), slice(2500, None)
rmse = lambda p: np.sqrt(((p - y[te]) ** 2).mean())

w = np.linalg.lstsq(np.c_[X[tr], np.ones(2000)], y[tr], rcond=None)[0]
model, n = boost(X[tr], y[tr], X[va], y[va])
print("linear      ", rmse(np.c_[X[te], np.ones(500)] @ w).round(3))
print("single tree ", rmse(Tree(depth=6).fit(X[tr], y[tr]).predict(X[te])).round(3))
print(f"boosting     {rmse(model(X[te])):.3f} with {n} trees   (noise floor 0.300)")
```

Run it: `python learn.py run 7`. On a laptop CPU it prints (times will differ):

```text
linear       1.214
single tree  0.467
boosting     0.349 with 143 trees   (noise floor 0.300)
```

## In production

Use LightGBM, XGBoost or CatBoost: the same idea with histograms, regularisation and categorical handling. Few parameters really matter: learning rate, leaves, minimum samples per leaf, row and column sampling. Fix the learning rate at 0.05, use early stopping and search the others. To explain predictions there are SHAP values: they tell you what the model used, not what causes the phenomenon.

## Where it breaks

- **It does not extrapolate.** A tree returns averages seen in training: on a growing trend it predicts a ceiling.
- **Identifiers as features.** With enough distinct values the tree memorises customers.
- **Early stopping on the test set.** The number of trees is a hyperparameter: choose it on validation.

## Exercise: The split at the heart of XGBoost

Modern boosting libraries choose splits with gradients and Hessians, and learn on which side **missing** values should go. Implement that single search: it is most of what makes them good on messy tables.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 7
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Enter a finished tabular Kaggle competition with LightGBM. **Done when** the gap between your local validation and the private score is small: that matters more than your rank.

## Check your understanding

**1. How are random forests and boosting opposites?**

- **A.** Forests average deep independent trees, boosting adds small trees in sequence
- **B.** Forests only use numbers
- **C.** Boosting cannot overfit

<details>
<summary>Answer</summary>

**A.** The former cut variance, the latter cuts bias one step at a time.

</details>

**2. You halve the boosting learning rate. What else must change?**

- **A.** Nothing
- **B.** You need about twice as many trees
- **C.** You need half as many trees

<details>
<summary>Answer</summary>

**B.** Shorter steps, more steps. Let early stopping decide.

</details>

## Go deeper

- [XGBoost: Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)

---

[← 6. Logistic regression and decision thresholds](../06-logistic-regression/README.md) &nbsp;·&nbsp; [8. Clustering and PCA without labels →](../08-clustering-pca/README.md)
