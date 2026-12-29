[ML Engineer from scratch](../../../README.md) / [Evaluating a model properly](../README.md)

# Rare classes and calibrated probabilities

If the model says 30%, does it really happen 30 times in 100? You learn to check it, to see why balancing the classes ruins the probabilities and to correct them in three ways.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/18-calibration-imbalance/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/calibration-imbalance)

## Why you need it

A bank lends 10,000 euros to a thousand people. The model says each has a 6% probability of not paying it back. How much money should the bank set aside? Simple: $10{,}000 \times 0.06 = 600$ euros per person, 600,000 in all.

But what if the model, because of the way it was trained, said 32% instead of 6%? The bank would lock up 3.2 million and turn down excellent customers. The funny thing is that its **ROC AUC** could be identical: it puts customers in the right order, only the numbers are wrong.

The order is enough to decide *who to call first*. As soon as you multiply a probability by money, or compare it with a computed threshold, the number must be **true**. Such a model is called **calibrated**.

Calibration breaks mostly when the class you care about is rare, because all the advice you find around says to "balance the data". In this lesson you will learn:

- to check whether the probabilities are honest;
- to see what really happens when you balance the classes;
- to correct the probabilities with a formula, with **Platt scaling** and with **isotonic regression**;
- to decide what to do when the rare examples are very few.

## How it works

### What "calibrated" means

Think of the weather forecast. Take all the days on which it said "70% chance of rain". If it rained on about 70 of those days in 100, the forecast is calibrated. In symbols:

$$
P(\text{it happens} \mid \text{the model says } p) = p
$$

The vertical bar is read "given that": *the probability that it happens, given that the model said $p$, is exactly $p$*.

Notice what it does **not** say. A forecast that answers "30%" every day, in a city where it rains 30 days in 100, is perfectly calibrated, and completely useless. So two different qualities are needed:

- **telling apart**: giving high numbers to the real cases and low ones to the others. The ROC AUC measures it;
- **being calibrated**: using numbers that match reality.

### How to check it

On a single case you cannot verify anything: it said 70% and it did not happen, that can be. You must put similar cases together. You do it like this:

1. sort the predictions from lowest to highest and split them into groups, say ten, with the same number of cases;
2. in each group compute the average predicted probability and the percentage of cases in which it really happened;
3. compare the two numbers.

The chart that comes out is called a **reliability diagram**.

![The reliability diagram of the two models](figures/diagram.en.svg)

*The green model follows the diagonal. The orange one says 86% where it happens 34% of the times.*

To sum it up in one number you use the **ECE** (*expected calibration error*), the average gap between what the model says and what happens:

$$
\text{ECE} = \sum_{g} \frac{n_g}{n}\,\bigl|\,\text{predicted}_g - \text{observed}_g\,\bigr|
$$

$n_g$ is the number of cases in group $g$, $n$ the total. An ECE of 0.02 means: on average it is off by 2 percentage points.

Then there is the **Brier score**, which is simply the squared error between probability and outcome (1 if it happened, 0 if not):

$$
\text{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)^2
$$

It measures the two qualities together: it goes down if you tell cases apart better *and* if you are better calibrated.

### What happens when you balance the classes

Loans not paid back are 6 in 100. A piece of advice you will find everywhere is: "the model will ignore the rare class, so copy it until it is half of the data". This technique is called **oversampling**.

![The real world and the one shown to the model](figures/balance.en.svg)

*The model learns from the second picture, and thinks one loan in two ends badly.*

The copies add no information: they are rows you already had. Only the starting percentage changes, and the model believes it. The result: the order of the customers stays about the same, but all the probabilities inflate.

The same happens if you give more weight to the rare class, for example with `class_weight="balanced"`, or if you throw away part of the frequent cases (**undersampling**).

So why do people do it? Usually because of a misunderstanding. With the threshold fixed at 0.5 the model trained on the real data hardly ever flags anyone, and seems to "ignore" the rare class. It does not ignore it: it gives it honest, therefore low, probabilities. The right cure is **moving the threshold**, as you did in the lesson on logistic regression.

### First correction: a formula

If you know how much you altered the percentages, you can go back. Remember the odds, that is $p/(1-p)$? Balancing always multiplies the odds by the same number. So you just divide:

$$
\text{true odds} = \text{odds of the model} \times
\frac{r / (1 - r)}{t / (1 - t)}
$$

$r$ is the true percentage of rare cases, $t$ the one used in training. With $t = 0.5$ the denominator is 1, and with $r = 0.062$ you multiply by 0.066. A customer to whom the model gave 50% (odds 1) becomes 6.2%.

This formula is also handy when reality changes: if rare cases go from 6% to 3%, you can update the probabilities without retraining.

### Second correction: Platt scaling

Often you do not know why the probabilities are wrong. Then you learn the correction from the data. Set aside a few thousand cases, look at the scores $z$ of the model and train a small logistic regression with **a single feature**, the score itself:

$$
p = \sigma(a \cdot z + b)
$$

Only two numbers to find: $a$ corrects a model that is too sure or too shy, $b$ moves everything up or down. It is called **Platt scaling**. An even simpler version, **temperature scaling**, only uses $a$, and is the most common with neural networks.

### Third correction: isotonic regression

What if the right correction is not S-shaped? **Isotonic regression** only asks one thing: *if the score goes up, the probability must not go down*. The result is a staircase.

![Platt and isotonic compared](figures/maps.en.svg)

*With 5,000 cases the blue steps follow the green curve well. With 100 cases the orange staircase is almost made up.*

It is more flexible, so it needs more data. Rule of thumb: below a thousand cases use Platt, above that try both and compare.

## Build it

### Step 1: twenty days of weather

Ten times it said 10%, ten times 70%. Let us count what happened.

```python
import numpy as np

said = np.array([0.1] * 10 + [0.7] * 10)                   # what the forecaster said
rained = np.array([1] + [0] * 9 + [1] * 5 + [0] * 5)       # what happened
for p in (0.1, 0.7):
    days = said == p
    print(f"said {p:.0%}: it rained {rained[days].mean():.0%} of the times, over {days.sum()} days")
```
```text
said 10%: it rained 10% of the times, over 10 days
said 70%: it rained 50% of the times, over 10 days
```

On 10% it is perfect, on 70% it seems to exaggerate: it rained half of the times. But these are only ten days, and the difference is two days of rain. Keep it in mind: we will come back to it in the last step.

### Step 2: loans and honest probabilities

We create 45,000 fake loans, about 6 in 100 of which not paid back, and split them into three groups: training, calibration, test. `reliability` splits the predictions into groups with the same number of loans: `np.quantile` finds the borders and `np.digitize` says in which group each value falls.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def loans(n):
    X = rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(X @ [1.5, -1, 0.5, 0] - 4)))
    return X, (rng.random(n) < p).astype(int)              # 1: the loan is not paid back

def reliability(y, p, bins=5):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])
    group = np.digitize(p, edges)                          # groups with the same number of loans
    parts = [group == g for g in range(bins) if (group == g).any()]
    return [(p[part].mean(), y[part].mean(), part.mean()) for part in parts]

def ece(y, p): return sum(share * abs(a - b) for a, b, share in reliability(y, p, 10))

Xtr, ytr = loans(20_000)
Xcal, ycal = loans(5_000)                                  # kept aside for the corrections
Xte, yte = loans(20_000)
print(f"loans not paid back: {ytr.mean():.1%}")
plain = LogisticRegression().fit(Xtr, ytr)
p_plain = plain.predict_proba(Xte)[:, 1]
for a, b, _ in reliability(yte, p_plain):
    print(f"predicted {a:6.1%}   observed {b:6.1%}")
print(f"ECE {ece(yte, p_plain):.4f}")
```
```text
loans not paid back: 6.2%
predicted   0.2%   observed   0.3%
predicted   0.8%   observed   0.7%
predicted   2.1%   observed   1.5%
predicted   5.4%   observed   5.0%
predicted  22.7%   observed  23.1%
ECE 0.0034
```

The two columns match almost everywhere, and the ECE is 0.0034: on average it is off by a third of a point. Logistic regression trained on the real data is already calibrated, without doing anything.

Look at the last row but one: even among the **riskiest** fifth of customers the average probability is only 23%. That is why with the threshold at 0.5 it would flag almost nobody.

### Step 3: balancing

`rng.choice(bad, len(good))` draws the unpaid loans again, with repetition, until there are as many as the others.

```python
bad, good = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
rows = np.concatenate([good, rng.choice(bad, len(good))])  # copy the bad ones until they are half
over = LogisticRegression().fit(Xtr[rows], ytr[rows])
p_over = over.predict_proba(Xte)[:, 1]

def report(name, p):
    print(f"{name:18s} average {p.mean():5.1%}  AUC {roc_auc_score(yte, p):.3f}  "
          f"ECE {ece(yte, p):.3f}  Brier {((p - yte) ** 2).mean():.3f}")

print(f"truth: {yte.mean():.1%}")
report("as they are", p_plain)
report("half and half", p_over)
```
```text
truth: 6.1%
as they are        average  6.2%  AUC 0.880  ECE 0.003  Brier 0.045
half and half      average 31.6%  AUC 0.880  ECE 0.255  Brier 0.147
```

The AUC is identical: 0.880 against 0.880. Copying rows taught **nothing** new. In exchange the average probability went from 6% to 32%, and the Brier score tripled.

### Step 4: going back with the formula

```python
def back_to_reality(p, train_share, real_share):
    odds = p / (1 - p)
    odds *= (real_share / (1 - real_share)) / (train_share / (1 - train_share))
    return odds / (1 + odds)

report("corrected prior", back_to_reality(p_over, 0.5, ytr.mean()))
```
```text
corrected prior    average  6.2%  AUC 0.880  ECE 0.003  Brier 0.045
```

The same numbers as the honest model. The formula works because we knew exactly what we had altered.

### Step 5: Platt scaling

Now let us pretend we do not know why the probabilities are inflated. `decision_function` returns the score before the sigmoid. We train the mini regression on the 5,000 loans set aside. `C=1e6` removes almost all the penalty on the weights: with only two parameters it is not needed.

```python
z = over.decision_function(Xcal)[:, None]                  # the scores before the sigmoid
platt = LogisticRegression(C=1e6).fit(z, ycal)             # two numbers: a slope and a shift
print(f"slope {platt.coef_[0, 0]:.2f}, shift {platt.intercept_[0]:.2f}")
report("Platt scaling", platt.predict_proba(over.decision_function(Xte)[:, None])[:, 1])
```
```text
slope 1.05, shift -2.75
Platt scaling      average  6.2%  AUC 0.880  ECE 0.002  Brier 0.045
```

The slope is 1.05, almost 1: the order was already fine. The shift is −2.75: all the scores must go down. That number is no mystery: it is the logarithm of 0.066, the factor of the previous formula, give or take a small error. The data rediscovered it on their own.

### Step 6: isotonic regression, from scratch

The algorithm has a funny name, *pool adjacent violators*: "merge the neighbours who break the rule". Go through the cases from the lowest score. Each new case is a block. If the average of a block is higher than that of the next one the rule is broken: you merge them and check again.

```python
def isotonic(score, y):
    order = score.argsort()
    blocks = []                                            # [sum, how many] of neighbours together
    for v in y[order]:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()                    # it went down: merge the last two blocks
            blocks[-1][0] += total
            blocks[-1][1] += count
    steps = np.concatenate([[t / c] * c for t, c in blocks])
    return lambda new: np.interp(new, score[order], steps)

for n in (100, 1000, 5000):
    f = isotonic(z[:n, 0], ycal[:n])
    report(f"isotonic, {n}", np.clip(f(over.decision_function(Xte)), 0, 1))
```
```text
isotonic, 100      average  3.4%  AUC 0.827  ECE 0.027  Brier 0.050
isotonic, 1000     average  4.8%  AUC 0.877  ECE 0.013  Brier 0.047
isotonic, 5000     average  6.3%  AUC 0.879  ECE 0.005  Brier 0.046
```

With 100 cases the ECE is 0.027 and even the **AUC drops**, from 0.880 to 0.827: the steps are so wide that different customers get the same number. With 5,000 cases it is almost level with Platt. Here it does not beat it, because the right correction already had the shape of a sigmoid.

### Step 7: what it costs, and how far to trust the measure

First part: each loan has an amount. The expected loss is the sum of amount times probability. Second part: we measure the ECE of a **perfect** model, which always states the exact probability, with 100, 1,000 and 10,000 cases.

```python
amounts = rng.lognormal(9, 0.6, len(yte))                  # size of each loan, in euros
lost = (amounts * yte).sum() / 1e6
for name, p in {"as they are": p_plain, "half and half": p_over}.items():
    print(f"{name:14s} expected losses {(amounts * p).sum() / 1e6:6.1f} million, real {lost:.1f}")

for n in (100, 1000, 10_000):                              # a perfect model, measured on n cases
    e = []
    for _ in range(200):
        p = rng.uniform(0, 0.2, n)
        e.append(ece((rng.random(n) < p).astype(int), p))
    print(f"perfect model on {n:5d} cases: ECE {np.mean(e):.3f}")
```
```text
as they are    expected losses   12.0 million, real 11.2
half and half  expected losses   61.2 million, real 11.2
perfect model on   100 cases: ECE 0.068
perfect model on  1000 cases: ECE 0.022
perfect model on 10000 cases: ECE 0.007
```

![Expected losses with the two models](figures/losses.en.svg)

*The two models have the same AUC. One of them would make the bank lock up 50 million too many.*

The last three rows explain the doubts of step 1. With 100 cases even a perfect model has an ECE of 0.068, just by chance.

![The ECE of a perfect model as cases grow](figures/noise.en.svg)

*Before saying "it is badly calibrated", check how many cases you used to measure it.*

Run it: `python learn.py run 18`.

## In production

### With scikit-learn

`CalibratedClassifierCV` takes any model and adds the correction, using cross-validation so as not to calibrate on the training data.

```python
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.ensemble import HistGradientBoostingClassifier

base = HistGradientBoostingClassifier()
model = CalibratedClassifierCV(base, method="sigmoid", cv=5)   # "isotonic" with many data
model.fit(X_train, y_train)

CalibrationDisplay.from_estimator(model, X_test, y_test, n_bins=10, strategy="quantile")
```

`strategy="quantile"` creates groups with the same number of cases. The default uses groups of equal width, and with a rare class it leaves the high ones almost empty.

### Which models need a correction

| Model | How it usually is |
|---|---|
| Logistic regression, unbalanced data | Already calibrated |
| Gradient boosting stopped in time | Fairly calibrated, to be checked |
| Random forest | Shy: it avoids 0% and 100% |
| Large neural networks | Often too sure |
| Any model with classes balanced by hand | Inflated, always correct it |

### When the rare class is really rare

With 40 positive cases in all, no technique works miracles. In order of usefulness:

1. **collect more real cases**, even just a hundred: it is worth more than any trick;
2. look among the cases the model finds doubtful, and have a person label them;
3. add features based on what people in the field know;
4. if positives hardly exist, change the question: "how unusual is this case?". That is **anomaly detection**, which has a lesson of its own in this module;
5. try class weights, and then recalibrate.

**SMOTE**, often mentioned, creates fake rare examples halfway between two real ones. It can help, but with features like "job" or "number of children" it creates impossible people. Always compare it with simply moving the threshold.

### Calibrate often, train less

Finding two numbers takes seconds and a few thousand recent cases. Many teams retrain the model every three months and recalibrate it every week. And they check calibration **by group** too: a model can be right on average and exaggerate for one region while being too optimistic for another.

## Where it breaks

**You copy the rare cases before splitting.** The copies end up in both training and test, and the exam becomes very easy. Split first, then copy only in the training set.

**You balance the test set too.** The test must look like the real world. If it is half and half, the precision you measure will never exist in production.

**You calibrate on the training data.** There the model is more confident than it will be tomorrow, so you learn the wrong correction.

**You look at the ECE alone.** A model that always answers "6%" has an ECE of almost zero. Always put the AUC or the Brier score next to it.

**You compare ECEs computed with different groups.** With 10 or 50 groups, equally wide or equally full, you get different numbers. Fix the method once and do not change it.

**You confuse "high probability" with "good reason".** A well-calibrated 90% says how often it happens, not why. To explain a decision you need other tools.

## Key terms

| Term | What it means |
|---|---|
| Calibrated | When it says 30%, it really happens about 30 times in 100 |
| Reliability diagram | Chart comparing predicted probabilities and observed frequencies |
| ECE | The average gap between the two, group by group |
| Brier score | Squared error between probability and outcome |
| Oversampling | Copying the rare cases to have more of them |
| Undersampling | Throwing away part of the frequent cases |
| Class weight | Making mistakes on one class count more |
| Platt scaling | Correcting the scores with a slope and a shift |
| Temperature scaling | Like Platt, but with the slope only |
| Isotonic regression | Correcting with a staircase that never goes down |
| Anomaly detection | Looking for what is unusual, without labelled examples |
| SMOTE | Creating fake rare examples between two real ones |

## Exercise: Honest probabilities again

- **`fit_temperature`** corrects a model that is too sure (or too shy) with **a single number**, the temperature `T`: the scores are divided by `T` before the sigmoid. With `T = 1` nothing changes, with `T = 2` all the probabilities move closer to 50%. You must find the `T` with the lowest cross-entropy. The loss is shaped like a single valley, so you can narrow the interval a little at a time. *Hint: in each round try two inner points and throw away the part behind the worse one. Work on the logarithm of `T`.*
- **`correct_prior`** is the formula of the lesson: you trained with one percentage of positive cases, the world has another. It must work even with probabilities of exactly 0 or 1. *Hint: to avoid dividing by zero write the formula as `p * f / (p * f + 1 - p)`.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 18
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** You trained with half positive cases, but in reality they are 10%. The model says 80%. What is the correct probability? *Hint: the odds are 4, and the factor is $0.1/0.9$.*
2. **Weights instead of copies.** Replace oversampling with `LogisticRegression(class_weight="balanced")`. Does anything change? *Hint: compare average, AUC and ECE with the "half and half" row.*
3. **Different groups.** Compute the ECE of the honest model with 5, 20 and 100 groups. What do you notice? *Hint: more groups means fewer cases in each.*
4. **The world changes.** Generate a new test set in which unpaid loans are about twice as many (change −4 to −3.1) and correct the probabilities with the formula of step 4. *Hint: `train_share` is the old percentage, `real_share` the new one.*

**Done when** you have taken an already trained classifier, drawn its reliability diagram, at least halved the ECE without changing the AUC and checked two subgroups.

## Check your understanding

**1. A model says "70%" for a hundred customers and 40 of them do not pay. How is the model?**

- **A.** Well calibrated
- **B.** It exaggerates: it promises 70 and 40 happen
- **C.** Too cautious

<details>
<summary>Answer</summary>

**B.** Calibrated means that the percentage stated matches the one observed. Here the gap is 30 points.

</details>

**2. You copy the rare cases until they are half of the training set. What happens?**

- **A.** The AUC stays about the same and the probabilities inflate
- **B.** The AUC doubles
- **C.** The probabilities become more honest

<details>
<summary>Answer</summary>

**A.** The model sees a world where one loan in two is not paid back. It ranks customers as before, but promises five times the real risk.

</details>

**3. You only have 200 examples to calibrate with. Which method do you choose?**

- **A.** Isotonic regression, because it is more flexible
- **B.** Platt scaling, because it has only two parameters
- **C.** Neither: with 200 examples the probabilities are already right

<details>
<summary>Answer</summary>

**B.** Few parameters can be estimated from few data. In the lesson, isotonic with 100 examples makes even the AUC worse.

</details>

**4. Why not calibrate on the same data you trained the model on?**

- **A.** Because it takes too long
- **B.** Because the law forbids it
- **C.** Because there the model is more confident than it will be on new data

<details>
<summary>Answer</summary>

**C.** On examples already seen the scores are too good. The correction must be learnt on data set aside.

</details>

**5. A model's ECE is 0.07, measured on 100 cases. What do you conclude?**

- **A.** That it is badly calibrated
- **B.** Almost nothing: on 100 cases even a perfect model gives about 0.07
- **C.** That it is perfect

<details>
<summary>Answer</summary>

**B.** With few cases per group the frequencies dance on their own. Before judging you need thousands of examples.

</details>

## Go deeper

- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [imbalanced-learn: User guide](https://imbalanced-learn.org/stable/user_guide.html)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)

---

[← 17. Precision, recall and the other metrics](../17-classification-metrics/README.md) &nbsp;·&nbsp; [19. Feature engineering: giving the model the right questions →](../19-feature-engineering/README.md)
