"""Trees and gradient boosting

Each tree corrects the last: the method to beat on tabular data.
https://futureintelligence.space/academy/paths/ml-engineer/gradient-boosting
"""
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
