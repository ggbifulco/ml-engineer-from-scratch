"""Clustering and PCA: finding groups without labels

What kinds of customers do we have? Nobody wrote the answer in the data. You build k-means and PCA from scratch and learn to tell when the groups really exist and when you are imagining them.
https://futureintelligence.space/academy/paths/ml-engineer/clustering-pca
"""
import numpy as np

visits = np.array([1, 2, 2, 9, 10, 11])                    # visits a month
spend = np.array([12, 15, 10, 40, 45, 38])                 # euros per visit
people = np.c_[visits, spend].astype(float)

def distances(A, B):                                       # squared, every row from every centre
    return ((A[:, None] - B[None]) ** 2).sum(-1)

centres = people[[0, 1]]                                   # start from two people, badly chosen
for turn in range(4):
    group = distances(people, centres).argmin(1)           # 1. everyone to the nearest centre
    print(f"turn {turn}: groups {group}, centres {centres.round(1).tolist()}")
    centres = np.array([people[group == j].mean(0) for j in (0, 1)])   # 2. centres to the middle

rng = np.random.default_rng(1)

def kmeans(X, k, restarts=10, turns=50, spread_out=True):
    best = (np.inf, None)
    for _ in range(restarts):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                                  # far points are more likely to be chosen
            d = distances(X, C).min(1) if spread_out else np.ones(len(X))
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(turns):
            g = distances(X, C).argmin(1)
            C = np.array([X[g == j].mean(0) if (g == j).any() else C[j] for j in range(k)])
        inertia = distances(X, C).min(1).sum()
        if inertia < best[0]:
            best = (inertia, C)
    return best

true_centres = np.array([[0, 0], [6, 0], [0, 6], [6, 6]])
blobs = np.concatenate([c + rng.normal(size=(80, 2)) for c in true_centres])
for name, spread_out in {"random start": False, "k-means++": True}.items():
    results = [kmeans(blobs, 4, restarts=1, spread_out=spread_out)[0] for _ in range(50)]
    print(f"{name:12s} best {min(results):.0f}, worst {max(results):.0f}, "
          f"good starts {np.mean(np.array(results) < 1.05 * min(results)):.0%}")

def silhouette(X, group):
    D = np.sqrt(distances(X, X))
    scores = []
    for i in range(len(X)):
        same = group == group[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)      # average distance from its own group
        b = min(D[i, group == j].mean() for j in set(group) if j != group[i])   # nearest other
        scores.append((b - a) / max(a, b))
    return np.mean(scores)

for k in range(2, 8):
    inertia, C = kmeans(blobs, k)
    group = distances(blobs, C).argmin(1)
    print(f"{k} groups: inertia {inertia:5.0f}, silhouette {silhouette(blobs, group):.2f}")

def stability(X, k, rounds=10):
    scores = []
    for _ in range(rounds):
        order = rng.permutation(len(X))
        half = len(X) // 2
        a, b = (distances(X, kmeans(X[part], k)[1]).argmin(1)
                for part in (order[:half], order[half:]))
        A, B = a[:, None] == a, b[:, None] == b            # which pairs are together?
        scores.append((A & B).sum() / (A | B).sum())
    return np.mean(scores)

noise = rng.normal(size=(320, 2)) * 3                      # one cloud, no groups at all
for name, X in {"four groups": blobs, "pure noise": noise}.items():
    group = distances(X, kmeans(X, 4)[1]).argmin(1)
    print(f"{name:11s} silhouette {silhouette(X, group):.2f}, stability {stability(X, 4):.2f}, "
          f"sizes {np.bincount(group)}")

n = 500
fitness = rng.normal(size=n)                               # hidden: nobody measured it
speed = 12 + 2.0 * fitness + rng.normal(0, 0.7, n)         # km/h
pulse = 62 - 7 * fitness + rng.normal(0, 3, n)             # beats per minute at rest
steps = 8000 + 2500 * fitness + rng.normal(0, 900, n)      # steps a day
height = rng.normal(170, 9, n)                             # cm, unrelated
data = np.c_[speed, pulse, steps, height]

def pca(X):
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return S ** 2 / (S ** 2).sum(), Vt                     # share of variance, directions

share, directions = pca(data)
print("raw data:    share", share.round(3), "first direction", np.abs(directions[0]).round(2))
Z = (data - data.mean(0)) / data.std(0)
share, directions = pca(Z)
print("same scale:  share", share.round(3), "first direction", np.abs(directions[0]).round(2))

first = Z @ directions[0]                                  # four numbers become one
print("link with the hidden fitness:", abs(np.corrcoef(first, fitness)[0, 1]).round(2))
for k in (1, 2, 3):
    codes = Z @ directions[:k].T                           # compress
    back = codes @ directions[:k]                          # rebuild
    print(f"{k} numbers per person: lost {((Z - back) ** 2).sum() / (Z ** 2).sum():.1%}")

odd = np.array([[16.0, 78.0, 13000.0, 171.0]])             # very fast, but with a high pulse
z = (odd - data.mean(0)) / data.std(0)
gap = lambda A: ((A - A @ directions[:2].T @ directions[:2]) ** 2).sum(1)
print(f"rebuilding error: usually below {np.quantile(gap(Z), 0.99):.2f}, here {gap(z)[0]:.2f}")

for columns in (2, 20, 500):
    X = rng.uniform(size=(500, columns))
    d = np.sqrt(distances(X[:1], X[1:]))[0]
    print(f"{columns:3d} columns: nearest {d.min():.2f}, farthest {d.max():.2f}, "
          f"ratio {d.max() / d.min():.1f}")
