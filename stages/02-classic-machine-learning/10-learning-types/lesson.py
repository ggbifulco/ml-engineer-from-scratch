"""The ways of learning: a map of machine learning

Supervised, unsupervised, semi-supervised, self-supervised, reinforcement: five words for a single question, where does the right answer come from. You try them on a belt of peaches, and meanwhile build your first two models: k-NN and SVM.
https://futureintelligence.space/academy/paths/ml-engineer/learning-types
"""
import numpy as np
rng = np.random.default_rng(3)

def harvest(n):
    """Peaches: colour from 0 (green) to 100 (red), firmness in kg. Label: is it ripe?"""
    ripe = rng.random(n) < 0.5
    colour = np.where(ripe, rng.normal(66, 13, n), rng.normal(48, 13, n))
    firmness = np.where(ripe, rng.normal(3.0, 0.9, n), rng.normal(5.6, 0.9, n))
    return np.c_[np.clip(colour, 0, 100), firmness], ripe.astype(int)

X, y = harvest(200)                                        # the expert has tasted these
X_new, y_new = harvest(2000)                               # these arrive tomorrow
for (colour, firmness), label in zip(X[:4], y):
    print(f"colour {colour:3.0f}   firmness {firmness:.1f} kg   {'ripe' if label else 'unripe'}")

def knn(X, y, queries, k):
    """The most frequent answer among the k nearest examples"""
    d = ((queries[:, None] - X[None]) ** 2).sum(-1)        # every query from every example
    nearest = np.argsort(d, axis=1)[:, :k]
    return (y[nearest].mean(1) > 0.5).astype(int)

for k in (1, 5, 15, 51, 151):
    seen, new = (knn(X, y, A, k) == b for A, b in ((X, y), (X_new, y_new)))
    print(f"k = {k:3d}   on peaches already seen {seen.mean():6.1%}   on new ones {new.mean():.1%}")

mean, std = X.mean(0), X.std(0)
Z, Z_new = (X - mean) / std, (X_new - mean) / std          # same scale for both columns
for k in (1, 15, 51):
    print(f"k = {k:2d}   raw columns {(knn(X, y, X_new, k) == y_new).mean():.1%}"
          f"   same scale {(knn(Z, y, Z_new, k) == y_new).mean():.1%}")

def linear_svm(X, y, C=1.0, steps=4000, lr=0.01):
    """The line with the widest street: gradient descent on the hinge loss"""
    s, w, b = 2 * y - 1, np.zeros(X.shape[1]), 0.0         # answers as -1 and +1
    for t in range(steps):
        inside = s * (X @ w + b) < 1                       # in the street, or on the wrong side
        step = lr / (1 + t / 400)                          # shorter and shorter steps
        w -= step * (w - C * (s[inside] @ X[inside]))
        b += step * C * s[inside].sum()
    return w, b

w, b = linear_svm(Z, y)
right = lambda w, b: ((Z_new @ w + b > 0) == y_new).mean()
support = (2 * y - 1) * (Z @ w + b) < 1.02                 # the peaches touching the street
width = 2 / np.linalg.norm(w)
print(f"weights {w.round(2)}, street {width:.2f} wide, new peaches {right(w, b):.1%}")
w2, b2 = linear_svm(Z[support], y[support])
print(f"only the {support.sum()} support vectors:"
      f" weights {w2.round(2)}, new peaches {right(w2, b2):.1%}")

def sellable(A): return ((A[:, 1] > 2.6) & (A[:, 1] < 5.2)).astype(int)    # neither hard nor mush

def rbf(A, B, gamma=1.0):                                  # 1 for twins, almost 0 for strangers
    return np.exp(-gamma * ((A[:, None] - B[None]) ** 2).sum(-1))

def kernel_svm(X, y, C=10, turns=60):
    """One weight for each example, instead of one for each column"""
    s, K, a = 2 * y - 1, rbf(X, X) + 1, np.zeros(len(X))
    for _ in range(turns):
        for i in range(len(X)):                            # adjust one example at a time
            gap = 1 - s[i] * (K[i] @ (a * s))
            a[i] = np.clip(a[i] + gap / K[i, i], 0, C)
    return lambda Q: ((rbf(Q, X) + 1) @ (a * s) > 0).astype(int), a

ok, ok_new = sellable(X), sellable(X_new)
w, b = linear_svm(Z, ok)
predict, a = kernel_svm(Z, ok)
print(f"always the most common answer {max(ok_new.mean(), 1 - ok_new.mean()):.1%}")
print(f"straight line                 {((Z_new @ w + b > 0) == ok_new).mean():.1%}")
print(f"SVM with kernel               {(predict(Z_new) == ok_new).mean():.1%}"
      f"   ({(a > 1e-6).sum()} support vectors out of {len(a)})")
print(f"15 nearest neighbours         {(knn(Z, ok, Z_new, 15) == ok_new).mean():.1%}")

belt = np.array([[60, 3.2], [45, 5.9], [52, 14.0], [95, 7.4]])           # a stone is on the belt
def loneliness(A, k=5):                                    # distance from the k-th nearest peach
    d = np.sqrt(((((A - mean) / std)[:, None] - Z[None]) ** 2).sum(-1))
    return np.sort(d, axis=1)[:, k - 1]

limit = np.quantile(loneliness(X_new), 0.999)
for item, far in zip(belt, loneliness(belt)):
    print(f"colour {item[0]:3.0f}, firmness {item[1]:4.1f}: distance {far:.2f}"
          f"   {'STOP THE BELT' if far > limit else 'fine'}")

grip = [1, 2, 3, 4, 5]                                     # how hard the robot squeezes
intact = [0.10, 0.55, 0.90, 0.60, 0.15]                    # the robot does NOT know these numbers
tries, good = np.zeros(5), np.zeros(5)
for peach in range(500):
    if peach < 25 or rng.random() < 0.1: a = rng.integers(5)             # sometimes try at random
    else: a = np.argmax(good / np.maximum(tries, 1))       # otherwise the best so far
    tries[a] += 1
    good[a] += rng.random() < intact[a]                    # the reward: 1 if the peach is intact
print("grip     ", *[f"{g:5d}" for g in grip])
print("tries    ", *[f"{int(t):5d}" for t in tries])
print("estimate ", *[f"{v:5.0%}" for v in good / tries])
