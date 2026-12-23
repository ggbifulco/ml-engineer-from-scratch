[ML Engineer from scratch](../../../README.md) / [Classic models](../README.md)

# Clustering and PCA without labels

Finding structure in data, and knowing when you are making it up.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/08-clustering-pca/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/clustering-pca)

## Why you need it

Often there are no labels and the question is vague: "what kinds of customers do we have?". Unsupervised methods help you explore, but have a dangerous flaw: they always give an answer, even when there is nothing to find.

## How it works

**K-means** alternates two moves: assign each point to the nearest centre, move each centre to the mean of its points. It always converges, but to a local minimum: restart several times and keep the best.

**PCA** finds the directions of largest variance. It is the SVD of centred data, used to compress, denoise and visualise.

To decide whether groups are real:
- **Silhouette**: is each point closer to its own group than to the next one?
- **Stability**: repeating on half the data, do the same groups appear?
- **Usefulness**: would anyone act differently for each group?

## Build it

K-means with smart initialisation, silhouette and a stability test, on data with real groups and on pure noise.

```python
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
```

Run it: `python learn.py run 8`. On a laptop CPU it prints (times will differ):

```text
real groups k=2  silhouette 0.62  stability 1.00
real groups k=3  silhouette 0.80  stability 1.00
real groups k=4  silhouette 0.57  stability 0.69
pure noise  k=2  silhouette 0.08  stability 0.36
pure noise  k=3  silhouette 0.08  stability 0.25
pure noise  k=4  silhouette 0.08  stability 0.20
variance explained by 2 components: 0.9629787706387882
```

## In production

For text and images: embeddings, then reduction, then clustering. HDBSCAN is often preferable to k-means because it allows irregular shapes and leaves isolated points out instead of forcing them into a group. Give groups readable names by reading ten examples of each. If groups feed a process, freeze the centres: recomputing them nightly changes everyone's label.

## Where it breaks

- **Reading distances in a t-SNE or UMAP plot.** Sizes and gaps between groups are largely artefacts.
- **High dimensions.** Distances tend to look alike: reduce before clustering.
- **Eyeballing the elbow.** The inertia curve always falls. Decide on stability and usefulness.

## Exercise: Better starts, honest variance

K-means depends on where it begins. Implement the k-means++ initialisation, then a PCA that learns mean and directions on the training set only and applies the same ones to new data.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 8
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Group 1,000 real reviews or tickets by topic. **Done when** an outsider, reading five examples per group, gives the same name you did in at least three quarters of cases.

## Check your understanding

**1. K-means on completely random data returns…**

- **A.** an error
- **B.** K groups anyway
- **C.** a single group

<details>
<summary>Answer</summary>

**B.** The algorithm always splits. Checking that groups are stable and useful is up to you.

</details>

**2. Why standardise before PCA?**

- **A.** For speed
- **B.** Because PCA needs positive data
- **C.** Because a feature in large units would dominate the variance

<details>
<summary>Answer</summary>

**C.** Income in euros has more variance than age in years only because of the units.

</details>

## Go deeper

- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)

---

[← 7. Trees and gradient boosting](../07-gradient-boosting/README.md) &nbsp;·&nbsp; [9. Splitting data and stopping leakage →](../../03-not-being-fooled/09-data-splits-leakage/README.md)
