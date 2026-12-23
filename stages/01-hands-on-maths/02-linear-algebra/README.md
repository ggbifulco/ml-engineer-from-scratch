[ML Engineer from scratch](../../../README.md) / [Hands-on maths](../README.md)

# The linear algebra you actually use

Matrices as transformations, projections and SVD: what a model keeps and what it throws away.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/02-linear-algebra/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/linear-algebra)

## Why you need it

Every linear layer is a matrix, every embedding is a vector, every semantic search is a dot product. You do not need to invert matrices by hand. You need to see what a matrix does to space: which directions it stretches, which it squashes, which it erases.

## How it works

- **Dot product.** It measures how much two vectors point the same way, weighted by their lengths. Divide by the norms and you get cosine similarity.
- **Matrix times vector.** The result is a combination of the matrix columns. Columns are the vocabulary, the vector says how much of each to use.
- **Rank.** How many independent directions survive the transformation.
- **SVD.** Every matrix splits into rotation, stretch, rotation: `M = U · S · Vᵀ`. The values in `S` are sorted by importance, so keeping the first *k* gives the best possible rank-*k* approximation.

## Build it

We build data that looks 50-dimensional but hides only 3, and let the SVD find out.

```python
import numpy as np
rng = np.random.default_rng(1)

latent = rng.normal(size=(300, 3))              # the 3 real causes
mixing = rng.normal(size=(3, 50))               # spread over 50 sensors
X = latent @ mixing + 0.05 * rng.normal(size=(300, 50))

U, S, Vt = np.linalg.svd(X, full_matrices=False)
print("first singular values:", S[:6].round(1))  # a cliff after the third

def low_rank(k):
    return (U[:, :k] * S[:k]) @ Vt[:k]

for k in (1, 2, 3, 10):
    err = np.linalg.norm(X - low_rank(k)) / np.linalg.norm(X)
    stored = k * (U.shape[0] + Vt.shape[1])
    print(f"rank {k:2d}: error {err:.3f}, numbers stored {stored} of {X.size}")

# Projection: the component of v along a direction, and what is left
v, d = X[0], Vt[0]
along = (v @ d) * d
print("leftover is orthogonal:", np.isclose((v - along) @ d, 0))
```

Run it: `python learn.py run 2`. On a laptop CPU it prints (times will differ):

```text
first singular values: [144.  124.9 103.2   1.2   1.2   1.1]
rank  1: error 0.748, numbers stored 350 of 15000
rank  2: error 0.477, numbers stored 700 of 15000
rank  3: error 0.027, numbers stored 1050 of 15000
rank 10: error 0.023, numbers stored 3500 of 15000
leftover is orthogonal: True
```

## In production

Low rank is everywhere: LoRA trains two thin matrices instead of one huge one, PCA compresses features, recommender systems factorise the users × products matrix. To solve linear systems use `np.linalg.solve` or `lstsq`, never the explicit inverse: it is slower and numerically worse.

## Where it breaks

- **Cosine and dot product are not interchangeable.** They agree only on normalised vectors. If your embedding model does not normalise, the ranking changes.
- **Ill-conditioned matrices.** When the ratio between largest and smallest singular value is huge, small input errors explode in the output. Two nearly identical features are enough.
- **SVD without centring.** The first direction ends up describing the mean, not the variation.

## Exercise: Find the main direction by multiplying

You do not need a full decomposition to find what matters most in a matrix: keep multiplying by it and the strongest direction wins. Implement power iteration, peel off the components one by one, then choose the rank from the energy you want to keep.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 2
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Load a greyscale image as a matrix and rebuild it at rank 5, 20 and 80. **Done when** you have a plot of error against stored numbers and can name the smallest rank at which the image stays recognisable.

## Check your understanding

**1. What does a singular value close to zero tell you?**

- **A.** A direction the matrix nearly wipes out
- **B.** A computation error
- **C.** That the matrix is symmetric

<details>
<summary>Answer</summary>

**A.** Singular values are the stretch factors along orthogonal directions: zero means information lost.

</details>

**2. How many numbers does a rank-8 1000×1000 matrix need once factorised?**

- **A.** 1,000,000
- **B.** 8,000
- **C.** 16,000

<details>
<summary>Answer</summary>

**C.** Two factors, 1000×8 and 8×1000: exactly the idea LoRA is built on.

</details>

## Go deeper

- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
- [Mathematics for Machine Learning (free book)](https://mml-book.github.io/)

---

[← 1. Thinking in vectors with NumPy](../01-numpy-vectors/README.md) &nbsp;·&nbsp; [3. Probability for people who train models →](../03-probability-for-ml/README.md)
