"""Logistic regression: from probability to decision

Is this payment a fraud? You turn a score into a probability, train the model from scratch and discover that the right threshold is not 0.5: it depends on what mistakes cost.
https://futureintelligence.space/academy/paths/ml-engineer/logistic-regression
"""
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))

print("score  probability   odds")
for z in (-4, -2, 0, 1, 2, 4):
    p = sigmoid(z)
    print(f"{z:5d}  {p:11.3f}  {p / (1 - p):5.2f}")

rng = np.random.default_rng(0)

def make(n):
    amount = rng.normal(size=n)                            # standardised amount of the payment
    hour = rng.normal(size=n)                              # standardised hour of the day
    new_device = rng.integers(0, 2, n)                     # 1 if never seen before
    score = -5 + 1.2 * amount + 0.1 * hour + 1.8 * new_device
    return np.c_[amount, hour, new_device], (rng.random(n) < sigmoid(score)).astype(float)

Xtr, ytr = make(8000)                                      # to learn
Xva, yva = make(4000)                                      # to choose the threshold
Xte, yte = make(4000)                                      # for the final check
print(f"frauds: {ytr.mean():.1%} of the payments")

def loss(p, y): return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

w, b = np.zeros(3), 0.0
for step in range(2001):
    p = sigmoid(Xtr @ w + b)
    if step in (0, 10, 100, 500, 2000):
        print(f"step {step:4d}: loss {loss(p, ytr):.4f}")
    error = p - ytr                                        # prediction minus truth
    w -= 0.5 * Xtr.T @ error / len(ytr)
    b -= 0.5 * error.mean()

print("weights         ", w.round(2), " intercept", round(b, 2))
print("odds multiplier ", np.exp(w).round(2))
for amount, new in [(0, 0), (0, 1), (2, 0), (2, 1)]:
    p = sigmoid(np.array([amount, 0, new]) @ w + b)
    print(f"amount {amount:+d}, new device {new}: probability of fraud {p:.1%}")

COST_FP, COST_FN = 5, 100                                  # honest payment blocked, fraud missed

def cost(p, y, threshold):
    block = p >= threshold
    return (block & (y == 0)).sum() * COST_FP + (~block & (y == 1)).sum() * COST_FN

pva, pte = sigmoid(Xva @ w + b), sigmoid(Xte @ w + b)
grid = np.linspace(0.01, 0.9, 90)
best = grid[np.argmin([cost(pva, yva, t) for t in grid])]  # chosen on the validation set
print(f"formula {COST_FP / (COST_FP + COST_FN):.3f}, best on validation {best:.3f}")
for t in (0.5, best):
    accuracy = ((pte >= t) == yte).mean()
    print(f"threshold {t:.2f}: accuracy {accuracy:.1%}, cost {cost(pte, yte, t):,} euros")

REVIEW, CAPACITY = 2, 0.10                              # 2 euros per check, 10% of payments at most

def cost_with_people(p, y, low, high):
    block, review = p >= high, (p >= low) & (p < high)
    money = (block & (y == 0)).sum() * COST_FP + (~block & ~review & (y == 1)).sum() * COST_FN
    return money + review.sum() * REVIEW, review.mean()

options = [(*cost_with_people(pva, yva, a, c), a, c)
           for a in grid for c in grid if a <= c]
_, _, low, high = min(o for o in options if o[1] <= CAPACITY)
total, share = cost_with_people(pte, yte, low, high)
print(f"approve below {low:.2f}, block above {high:.2f}, ask a person in between")
print(f"cost {total:,} euros, {share:.1%} of the payments checked by a person")

def train(X, y, steps=3000, lr=0.5):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        error = sigmoid(X @ w + b) - y
        w, b = w - lr * X.T @ error / len(y), b - lr * error.mean()
    return lambda new: sigmoid(new @ w + b)

age = rng.uniform(-1, 1, 6000)                             # -1 is 18 years old, +1 is 90
accident = (rng.random(6000) < sigmoid(-3 + 4 * age ** 2)).astype(float)
half = slice(0, 3000), slice(3000, None)
for name, X in {"age": age[:, None], "age and age squared": np.c_[age, age ** 2]}.items():
    f = train(X[half[0]], accident[half[0]])
    p = f(X[half[1]])
    at = [np.abs(age[half[1]] - a).argmin() for a in (-1, 0, 1)]
    print(f"{name:20s} loss {loss(p, accident[half[1]]):.4f}, risk at 18, 54, 90: {p[at].round(2)}")
