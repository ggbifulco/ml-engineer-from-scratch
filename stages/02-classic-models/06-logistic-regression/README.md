[ML Engineer from scratch](../../../README.md) / [Classic models](../README.md)

# Logistic regression and decision thresholds

From probability to action: the threshold is a cost decision, not 0.5.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/06-logistic-regression/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/logistic-regression)

## Why you need it

A great many business decisions are a yes or a no: approve, block, call back. Logistic regression gives a probability, is fast, explainable and still hard to beat when the features are good. But the model does not decide: the threshold does, and that is yours to set.

## How it works

You compute a weighted sum as in linear regression, then the **sigmoid** `1 / (1 + e^-z)` squeezes it between 0 and 1. The weighted sum has a precise meaning: it is the log of the odds. The loss is cross-entropy, which is convex here: one minimum, no initialisation drama.

For the **threshold**, compare costs. If blocking an honest customer costs `FP` and letting a fraud through costs `FN`, act when `p > FP / (FP + FN)`. The formula holds when probabilities are calibrated; otherwise search for the threshold minimising cost on validation data.

## Build it

A fraud detector trained from scratch, with the threshold chosen in euros.

```python
import numpy as np
rng = np.random.default_rng(0)

def make(n):
    X = np.c_[rng.normal(size=n), rng.normal(size=n), rng.integers(0, 2, n)]  # amount, hour, new device
    logit = -3.5 + 1.2 * X[:, 0] + 0.1 * X[:, 1] + 1.8 * X[:, 2]
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)

sigmoid = lambda z: 1 / (1 + np.exp(-z))

def train(X, y, lr=0.5, steps=2000, l2=1e-3):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        g = sigmoid(X @ w + b) - y                 # the whole gradient of cross-entropy
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b

Xtr, ytr = make(8000); Xva, yva = make(4000); Xte, yte = make(4000)
w, b = train(Xtr, ytr)
print("odds multipliers:", np.exp(w).round(2), "(amount, hour, new device)")

COST_FP, COST_FN = 5, 100                          # annoyed customer vs. unpaid fraud
def cost(p, y, t):
    act = p >= t
    return (act & (y == 0)).sum() * COST_FP + (~act & (y == 1)).sum() * COST_FN

pva, pte = sigmoid(Xva @ w + b), sigmoid(Xte @ w + b)
grid = np.linspace(0.01, 0.9, 90)
best = grid[np.argmin([cost(pva, yva, t) for t in grid])]    # chosen on validation
print(f"theory {COST_FP / (COST_FP + COST_FN):.3f}, best on validation {best:.3f}")
for t in (0.5, best):
    print(f"threshold {t:.2f}: accuracy {((pte >= t) == yte).mean():.1%}, cost on test {cost(pte, yte, t)}")
```

The 0.5 threshold has the higher accuracy and the worse cost. There is no more concrete example of why accuracy is not the goal.

Run it: `python learn.py run 6`. On a laptop CPU it prints (times will differ):

```text
odds multipliers: [3.21 1.08 5.26] (amount, hour, new device)
theory 0.048, best on validation 0.050
threshold 0.50: accuracy 88.8%, cost on test 40440
threshold 0.05: accuracy 51.6%, cost on test 12440
```

## In production

Two thresholds often work better than one: below the first you approve, above the second you block, in the middle a person decides. Size the middle band by how many cases the team can review each day. Revisit costs with people who know the business every quarter: they change more often than the model.

## Where it breaks

- **Resampling classes and then using the probabilities.** After oversampling the probabilities are inflated. Move the threshold instead.
- **Perfect separation.** If a feature splits the classes exactly the weights grow for ever: it is usually information leaking from the future.
- **U-shaped relations.** The model is linear in the logits: a risk that is high for both the very young and the old means transforming age.

## Exercise: From probabilities to decisions

Fit the model with Newton's method, which needs a handful of steps instead of thousands, then turn its probabilities into the decision that costs least. With calibrated probabilities the best threshold has a formula: no search needed.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 6
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Choose a yes/no problem you know and have three people estimate the cost of both errors. **Done when** you show how the threshold changes with the three estimates and what staying at 0.5 would cost.

## Check your understanding

**1. A false negative costs 9 times a false positive. With calibrated probabilities the best threshold is…**

- **A.** 0.9
- **B.** 0.5
- **C.** 0.1

<details>
<summary>Answer</summary>

**C.** Threshold = cost_FP / (cost_FP + cost_FN) = 1 / 10.

</details>

**2. A coefficient of 0.7 means that raising the feature by 1…**

- **A.** probability rises by 0.7
- **B.** the odds multiply by about 2
- **C.** the class flips

<details>
<summary>Answer</summary>

**B.** exp(0.7) ≈ 2. The effect on probability depends on where you start.

</details>

## Go deeper

- [scikit-learn: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Google: Classification crash course](https://developers.google.com/machine-learning/crash-course/classification)

---

[← 5. Linear regression, seriously](../05-linear-regression/README.md) &nbsp;·&nbsp; [7. Trees and gradient boosting →](../07-gradient-boosting/README.md)
