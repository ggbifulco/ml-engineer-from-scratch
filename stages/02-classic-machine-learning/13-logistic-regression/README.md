[ML Engineer from scratch](../../../README.md) / [Classic machine learning](../README.md)

# Logistic regression: from probability to decision

Is this payment a fraud? You turn a score into a probability, train the model from scratch and discover that the right threshold is not 0.5: it depends on what mistakes cost.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/13-logistic-regression/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/logistic-regression)

## Why you need it

At 3:12 at night a payment of 890 euros arrives, from a phone never seen before. Is it the customer on holiday, or someone who stole their card? You have half a second to decide: approve or block.

Many decisions in a company have this shape: yes or no. Granting a loan, calling a customer back, sending a sample for a second test. It is called **binary classification**, because there are two possible answers.

**Logistic regression** is the first model to try. The name is misleading: it does not predict any number, like linear regression, but a **probability**. "This payment is a fraud with probability 33%". It is fast, easy to explain and, with good features, still hard to beat today. It is also the building block of neural networks: a neuron with a sigmoid is exactly a logistic regression.

But a probability is not yet a decision. If you only block above 50% you let almost every fraud through, if you block everything you lose your customers. In this lesson you will learn:

- to turn a weighted sum into a probability;
- to read the weights without being fooled;
- to choose the **threshold** in euros, not by feel;
- to involve a person only in the doubtful cases.

You need the previous lesson and the one on entropy and cross-entropy.

## How it works

### Why a straight line is not enough

Write 1 if the payment is a fraud and 0 if it is honest. You could draw a line through these points, as in the last lesson.

![A straight line and an S-curve on the same payments](figures/sigmoid.en.svg)

*Honest payments at the bottom, frauds at the top. The line goes out of bounds, the S-curve does not.*

For small amounts the line drops below 0%, for large ones it goes above 100%. Those are not probabilities. You need a curve that stays between 0 and 1, and changes quickly only in the doubtful area.

### First a score, then a probability

The model works in two steps. First it computes a **score**, with the usual weighted sum:

$$
z = b + w_1 x_1 + w_2 x_2 + \dots
$$

$z$ can be any number: very negative means "calm", very positive "suspicious". Then the **sigmoid** brings it between 0 and 1:

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

$\sigma$ is read "sigma". With $z = 0$ we have $e^0 = 1$, so $p = 1/2$. With $z = 4$ we have $e^{-4} \approx 0.018$, so $p \approx 0.98$. With $z = -4$ we get 0.018.

### Odds: thinking like a bettor

There is a useful way of reading $z$. The **odds** are the ratio between the probability that something happens and the probability that it does not:

$$
\text{odds} = \frac{p}{1 - p}
$$

If the probability is 75%, the odds are $0.75 / 0.25 = 3$: "three to one". With a few steps you find that $\ln(\text{odds}) = z$. So the score is the **logarithm of the odds**, also called the *logit*.

This explains the weights. If a feature goes up by 1, $z$ goes up by $w$, and the odds are **multiplied** by $e^w$. A weight of 1.65 means odds multiplied by 5.2.

![The probability of fraud with a known and a new device](figures/devices.en.svg)

*A new device always multiplies the odds by the same number. In probability, though, the increase depends on where you are.*

Careful: multiplying the odds by 5 does **not** mean multiplying the probability by 5. From 0.8% you go to 4%, from 8.5% to 33%, from 99% to 99.8%.

### A loss for probabilities

How do you know if a probability is good? The answer is **cross-entropy**, which you have already met. If the payment was a fraud and you had said 90%, the penalty is small. If you had said 1%, it is huge:

$$
L = -\frac{1}{n}\sum_{i=1}^{n}\Big[\,y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\Big]
$$

It looks complicated, but for each example only one piece survives. If $y_i = 1$ the second vanishes and $-\ln p_i$ is left. If $y_i = 0$ what is left is $-\ln(1 - p_i)$. In both cases it is *minus the logarithm of the probability given to the right answer*.

![The penalty by probability given to the right answer](figures/penalty.en.svg)

*At 90% you pay 0.11, at 50% 0.69, at 1% 4.61. Being sure and wrong is very expensive.*

The gradient is the same very handy one from the cross-entropy lesson:

$$
\frac{\partial L}{\partial w} = \frac{1}{n}\,X^\top (p - y)
$$

that is "prediction minus truth", weighted by the features. Here there is no direct formula like the one for linear regression, so you need gradient descent. There is good news, though: the loss is **convex**, it has the shape of a bowl. There is only one minimum, wherever you start.

### From probability to decision

The model says "33%". Do you block? It depends on what the two possible mistakes cost:

| | It was honest | It was a fraud |
|---|---|---|
| **You block** | False positive: annoyed customer, €5 | Good |
| **You approve** | Good | False negative: fraud paid, €100 |

Let us reason on the average cost. If you block, you are wrong with probability $1 - p$ and pay 5. If you approve, you are wrong with probability $p$ and pay 100. Blocking is worth it when the first cost is lower than the second:

$$
(1 - p)\cdot C_{FP} < p \cdot C_{FN}
\quad\Longrightarrow\quad
p > \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{5}{105} \approx 0.048
$$

$C_{FP}$ is the cost of a false positive, $C_{FN}$ that of a false negative. So the right **threshold** is about 5%, not 50%. 50% is fine only when the two mistakes cost the same.

![The cost as the threshold changes](figures/threshold.en.svg)

*At 0.5 the cost is twice as high as at 0.06. To the left of the minimum it rises again: by blocking everyone you lose customers.*

The formula works if the probabilities are **calibrated**, that is, if among the payments the model gives 5% to, 5% really are frauds. Logistic regression usually is, other models much less so. We will talk about it in the next module. If you do not trust it, try many thresholds on data the model has not seen and keep the cheapest.

### Two thresholds are better than one

Between "surely honest" and "surely fraud" there is a grey area. There it pays to let a person decide:

![The three zones created by two thresholds](figures/zones.en.svg)

*Below 0.07 you approve, above 0.13 you block, in between a person takes a look.*

People cost money too, and can only check a certain number of cases a day. The width of the middle zone depends on that, not on the maths.

### What if there are more than two classes?

If you must choose between "fraud", "customer mistake" and "all fine", you compute one score per class and pass them to **softmax**, which turns them into probabilities that add up to 1. The loss is still cross-entropy. With only two classes, softmax and sigmoid give the same result.

## Build it

### Step 1: from score to probability

```python
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))

print("score  probability   odds")
for z in (-4, -2, 0, 1, 2, 4):
    p = sigmoid(z)
    print(f"{z:5d}  {p:11.3f}  {p / (1 - p):5.2f}")
```
```text
score  probability   odds
   -4        0.018   0.02
   -2        0.119   0.14
    0        0.500   1.00
    1        0.731   2.72
    2        0.881   7.39
    4        0.982  54.60
```

From 0 to 1 the probability rises by 23 points, from 2 to 4 only by 10. Near the extremes you need a much higher score to move the probability a little. The odds, however, always multiply by 2.72 for each unit: that is $e$.

### Step 2: the payments

We generate fake payments whose true weights we know: 1.2 for the amount, 0.1 for the hour, 1.8 for the new device. `rng.random(n) < p` is true with probability `p`: this way fraud stays a random event, as in reality.

There are three groups of data. The extra one, the **validation** set, is for choosing the threshold without touching the test set.

```python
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
```
```text
frauds: 4.3% of the payments
```

Frauds are just over 4 in 100. Remember it: a model that always says "honest" would have almost 96% accuracy.

### Step 3: training

We start with all the weights at zero, giving 50% to every payment. At each step we compute "prediction minus truth" and correct.

```python
def loss(p, y): return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

w, b = np.zeros(3), 0.0
for step in range(2001):
    p = sigmoid(Xtr @ w + b)
    if step in (0, 10, 100, 500, 2000):
        print(f"step {step:4d}: loss {loss(p, ytr):.4f}")
    error = p - ytr                                        # prediction minus truth
    w -= 0.5 * Xtr.T @ error / len(ytr)
    b -= 0.5 * error.mean()
```
```text
step    0: loss 0.6931
step   10: loss 0.2639
step  100: loss 0.1611
step  500: loss 0.1427
step 2000: loss 0.1405
```

The first loss is 0.6931, which is $\ln 2$: it is what you pay for tossing a coin. If the first loss in your code is very different, there is a mistake before you even start.

### Step 4: reading the weights

```python
print("weights         ", w.round(2), " intercept", round(b, 2))
print("odds multiplier ", np.exp(w).round(2))
for amount, new in [(0, 0), (0, 1), (2, 0), (2, 1)]:
    p = sigmoid(np.array([amount, 0, new]) @ w + b)
    print(f"amount {amount:+d}, new device {new}: probability of fraud {p:.1%}")
```
```text
weights          [1.22 0.1  1.65]  intercept -4.83
odds multiplier  [3.4  1.1  5.22]
amount +0, new device 0: probability of fraud 0.8%
amount +0, new device 1: probability of fraud 4.0%
amount +2, new device 0: probability of fraud 8.5%
amount +2, new device 1: probability of fraud 32.6%
```

The model recovered the true weights quite closely: 1.22 instead of 1.2, 1.65 instead of 1.8. With more data it would get closer still.

A new device multiplies the odds by 5.2. The hour of the day hardly matters: 1.1. But look at the last four rows: for the same new device the probability rises by 3 points if the amount is normal, by 24 if it is high.

### Step 5: the threshold, in euros

`cost` counts the two kinds of mistakes and multiplies them by what they cost. The symbol `~` flips true and false: `~block` means "not blocked". We try 90 thresholds on the validation set and keep the best.

```python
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
```
```text
formula 0.048, best on validation 0.060
threshold 0.50: accuracy 96.1%, cost 15,215 euros
threshold 0.06: accuracy 81.8%, cost 7,545 euros
```

The formula says 0.048, the search 0.06: they are close, a sign that the probabilities can be trusted.

Now compare the last two rows. With the threshold at 0.5 accuracy is 14 points higher, and the cost is **twice as much**. If you only look at accuracy you choose the model that loses more money.

### Step 6: asking a person

A manual check costs 2 euros, and the office can look at no more than 10% of the payments. We try all the pairs of thresholds that respect this limit.

```python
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
```
```text
approve below 0.07, block above 0.13, ask a person in between
cost 6,647 euros, 9.4% of the payments checked by a person
```

The cost drops from 7,545 to 6,647 euros, with less than one payment in ten checked by hand. Here we assume the person is never wrong: in reality, measure their mistakes too.

### Step 7: when the risk is U-shaped

Car accidents are more frequent among very young and very old drivers. We give the model first only the age, then its square as well.

```python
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
```
```text
age                  loss 0.5264, risk at 18, 54, 90: [0.24 0.21 0.19]
age and age squared  loss 0.4143, risk at 18, 54, 90: [0.75 0.05 0.7 ]
```

With age alone the model says the risk is about 20% for everyone: to it, age is useless. With the square it finds 75% at 18, 5% at 54 and 70% at 90.

![With age alone the model cannot draw a U](figures/u-shape.en.svg)

*Each blue point is the real frequency of accidents in an age band.*

It is the same lesson as the residuals: a linear model is simple, so you have to suggest the right shape to it.

Run it: `python learn.py run 13`.

## In production

### With scikit-learn

`LogisticRegression` trains the model, `TunedThresholdClassifierCV` looks for the threshold that maximises the score you give it. We give it the cost with a minus sign.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def money_saved(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return -(5 * fp + 100 * fn)

model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
tuned = TunedThresholdClassifierCV(model, scoring=make_scorer(money_saved), cv=5)
tuned.fit(X_train, y_train)
print("threshold:", tuned.best_threshold_)
```

One oddity: `C` is the **inverse** of the penalty. A small `C` holds the weights back more.

### Costs are decided by those who know the job

The hardest part is not the code, it is filling in the table of costs. Talk to the people who handle complaints, to accounting, to customer service. Three tips:

- ask several people for an estimate and see how the threshold changes between the lowest and the highest;
- if the decision hardly changes, do not waste time refining the numbers;
- review the costs every three months: they change more often than the model.

Sometimes the cost depends on the single case. A 2,000 euro fraud is not the same as a 20 euro one. Then the threshold becomes different for each payment: $C_{FP} / (C_{FP} + \text{amount})$.

### Explaining a decision

The score is a sum, so you can show the pieces: "amount +2.4, new device +1.7, hour +0.1". Sort them from the largest and you have an explanation a customer can understand. In fields such as credit, giving a reason is often required by law.

### What to store for each decision

The probability, the threshold in force at that moment, the version of the model and the real outcome, when it arrives. Without the probability you will never be able to try a different threshold on past cases.

## Where it breaks

**You leave the threshold at 0.5 because it is the default.** scikit-learn's `predict` method uses 0.5 without telling you. Use `predict_proba` and decide yourself.

**You balance the classes and then trust the probabilities.** If you copy frauds until they are half the data, the model believes one fraud in two is normal and its probabilities inflate. Better to leave the data as they are and move the threshold.

**One feature separates the classes perfectly.** Its weight grows without end, because the larger it is the lower the loss. It is almost always an alarm bell: you are using information you would not have at decision time, such as "payment refunded".

**You read a weight as importance.** A weight of 0.001 on income in euros can matter more than a weight of 2 on a feature that is 0 or 1. Compare weights only after standardising.

**You choose the threshold on the test set.** It is a choice like any other: make it on the validation set. The test set is for measuring the final result, once.

**You forget that blocking changes the data.** If you block a payment you will never know whether it was really a fraud. After a year the model learns only from what it approved. Deliberately let through a small random share of doubtful cases, if the risk allows it.

## Key terms

| Term | What it means |
|---|---|
| Binary classification | Choosing between two answers, such as fraud or not |
| Sigmoid | The S-curve that brings any number between 0 and 1 |
| Odds | Probability that it happens divided by probability that it does not |
| Logit | The logarithm of the odds, the score before the sigmoid |
| Cross-entropy | The loss for probabilities: it punishes being sure and wrong |
| Convex | Bowl-shaped, with a single minimum |
| Threshold | The probability from which you act |
| False positive | An alarm for a harmless case |
| False negative | A serious case that was missed |
| Accuracy | The percentage of right answers, whatever the mistake |
| Calibrated | A model whose probabilities match the real frequencies |
| Validation set | The data on which choices are made, such as the threshold |
| Softmax | The version of the sigmoid for more than two classes |

## Exercise: From the model to the cheapest decision

Build a classifier and use it to decide while spending as little as possible.

- **`sigmoid`** must work with huge numbers too. The usual formula, with `z = -1000`, computes `e^1000` and the computer gives up. *Hint: for negative numbers use the equivalent form `e^z / (1 + e^z)`.*
- **`fit`** trains the model with **Newton's method**. Gradient descent only knows the slope; Newton also uses the curvature (the *Hessian* matrix) and gets there in about twenty steps instead of thousands. Both formulas are in the docstring. *Hint: at each step subtract `np.linalg.solve(H, gradient)` from the weights.*
- **`optimal_threshold`** is the formula from the lesson.
- **`expected_cost`** computes the average cost per case with a given threshold. *Hint: use `np.where` twice, once for each kind of mistake.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 13
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A payment has score $z = -1$. Compute probability and odds with a calculator, then check with step 1. *Hint: $e^{1} \approx 2.718$.*
2. **Change the costs.** Which threshold does the formula suggest if a false positive costs 50 euros and a false negative 50? And if it is 1 euro against 1,000? Check with step 5. *Hint: in the second case extend the grid towards zero.*
3. **Real amounts.** Add an amount in euros to each payment and make every missed fraud cost its amount. Compare a single threshold with one threshold per payment. *Hint: use `np.where` to compute the cost row by row.*
4. **An interaction.** Maybe a high amount is suspicious only if the device is new. Add the column `amount * new_device`, retrain and look at its weight. *Hint: in our fake data it should not help. Then change `make` so that it does.*

**Done when** you have picked a yes/no decision you know, asked three people what the two mistakes cost and can show how the threshold changes with the three estimates.

## Check your understanding

**1. Why not use a straight line to predict a yes or a no?**

- **A.** Because it is too slow
- **B.** Because it can return values below 0% or above 100%, which are not probabilities
- **C.** Because it only works with one feature

<details>
<summary>Answer</summary>

**B.** The sigmoid solves the problem: it takes any number and brings it between 0 and 1.

</details>

**2. The weight of the feature "new device" is 1.65, and the exponential of 1.65 is about 5.2. What does it mean?**

- **A.** That the probability of fraud goes up by 5.2 points
- **B.** That fraud is certain
- **C.** That the odds of fraud multiply by about 5

<details>
<summary>Answer</summary>

**C.** Weights act on the odds. The effect on the probability depends on where you start: from 0.8% you get to 4%, from 8.5% to 33%.

</details>

**3. Blocking an honest payment costs 5 euros, letting a fraud through costs 100. From which probability on is it worth blocking?**

- **A.** From 50%
- **B.** From about 5%
- **C.** From 95%

<details>
<summary>Answer</summary>

**B.** The threshold is 5 / (5 + 100), about 0.048. If one mistake costs twenty times the other, a suspicion is enough.

</details>

**4. With the threshold at 0.5 accuracy is 96.1%, with 0.06 it is 81.8%. Which do you choose for fraud detection?**

- **A.** 0.06, because it halves the cost of the mistakes
- **B.** 0.5, because accuracy is higher
- **C.** It makes no difference

<details>
<summary>Answer</summary>

**A.** Accuracy counts all mistakes the same. With rare frauds, a model that blocks almost nothing has a very high accuracy and loses you money.

</details>

**5. Accidents are frequent among the youngest and the oldest. The model only uses age and sees nothing. What do you do?**

- **A.** Raise the learning rate
- **B.** Collect ten times more data
- **C.** Add a column with the age squared

<details>
<summary>Answer</summary>

**C.** The score is a weighted sum, so with age alone it can only go up or down. With the square it can draw a U.

</details>

## Go deeper

- [scikit-learn: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Google: Classification crash course](https://developers.google.com/machine-learning/crash-course/classification)
- [MLU-Explain: Logistic Regression](https://mlu-explain.github.io/logistic-regression/)

---

[← 12. Linear regression: predicting a number](../12-linear-regression/README.md) &nbsp;·&nbsp; [14. Decision trees, random forests and gradient boosting →](../14-gradient-boosting/README.md)
