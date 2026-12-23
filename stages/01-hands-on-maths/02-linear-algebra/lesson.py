"""The linear algebra you actually use

Matrices as transformations, projections and SVD: what a model keeps and what it throws away.
https://futureintelligence.space/academy/paths/ml-engineer/linear-algebra
"""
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
