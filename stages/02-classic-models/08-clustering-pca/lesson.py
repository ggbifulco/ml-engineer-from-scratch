"""Clustering and PCA without labels

Finding structure in data, and knowing when you are making it up.
https://futureintelligence.space/academy/paths/ml-engineer/clustering-pca
"""
import numpy as np
rng = np.random.default_rng(0)

def sqdist(A, B): return ((A[:, None] - B[None]) ** 2).sum(-1)

def kmeans(X, k, restarts=8, iters=50):
    best = (np.inf, None)
    for _ in range(restarts):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                                    # k-means++: spread the seeds
            d = sqdist(X, C).min(1)
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(iters):
            lab = sqdist(X, C).argmin(1)
            C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        inertia = sqdist(X, C).min(1).sum()
        if inertia < best[0]: best = (inertia, C)
    return best[1]

def silhouette(X, lab):
    D = np.sqrt(sqdist(X, X)); out = []
    for i in range(len(X)):
        same = lab == lab[i]
        if same.sum() < 2: continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == j].mean() for j in set(lab) if j != lab[i])
        out.append((b - a) / max(a, b))
    return np.mean(out)

def stability(X, k, rounds=5):
    """Cluster two random halves; do they agree on which pairs belong together?"""
    s = []
    for _ in range(rounds):
        p = rng.permutation(len(X)); h = len(X) // 2
        a, b = (sqdist(X, kmeans(X[i], k)).argmin(1) for i in (p[:h], p[h:]))
        A, B = a[:, None] == a, b[:, None] == b
        s.append((A & B).sum() / (A | B).sum())
    return np.mean(s)

centers = rng.normal(0, 6, (3, 10))
real = np.concatenate([c + rng.normal(size=(100, 10)) for c in centers])
noise = rng.normal(size=(300, 10))
for name, X in {"real groups": real, "pure noise": noise}.items():
    for k in (2, 3, 4):
        lab = sqdist(X, kmeans(X, k)).argmin(1)
        print(f"{name:11s} k={k}  silhouette {silhouette(X, lab):.2f}  stability {stability(X, k):.2f}")

Z = real - real.mean(0)
S = np.linalg.svd(Z, compute_uv=False)
print("variance explained by 2 components:", (S[:2] ** 2).sum().round(1) / (S ** 2).sum().round(1))
