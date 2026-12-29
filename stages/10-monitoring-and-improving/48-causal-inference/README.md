[ML Engineer from scratch](../../../README.md) / [Monitoring and improving](../README.md)

# Causal inference: measuring an effect without an A/B test

Those who receive the coupon spend more. But is it thanks to the coupon? You learn to tell cause from correlation when you cannot run an experiment, with four methods, the checks that disprove them and their limits.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/48-causal-inference/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/causal-inference)

## Why you need it

Marketing presents a chart: those who received a coupon spend 51 euros a month, those who did not 35. "That is 16 euros more each. Let us send it to everyone."

You ask a single question: **who did you send it to?** "To the best customers, of course."

Then the chart says nothing about the coupon. It says that the best customers spend more, and we already knew that. Perhaps the coupon is worth 16 euros, perhaps 4, perhaps it loses money.

The safest way to find out is an A/B test: you draw lots for who receives it. But often you cannot. The campaign is already over. The change concerns a whole city. It is not right to deny a treatment, or to raise prices at random. What is left is the data of what happened.

**Causal inference** is the method for getting an answer about causes out of it, knowing which assumptions you are making. It is not an algorithm: it is a way of reasoning. In senior roles it matters a lot, because expensive decisions are almost always taken without an experiment.

## How it works

### The world you do not see

For each person there are two futures: their spending **with** the coupon, $Y(1)$, and their spending **without** it, $Y(0)$. The effect on them is the difference. The trouble is that you only ever see one.

You can however estimate the **average** effect, if you find people without a coupon who are similar enough to those who had it:

$$\text{average effect} = \mathbb{E}\,[\,Y(1) - Y(0)\,]$$

The letter $\mathbb{E}$ stands for the average over everyone. An A/B test works because the draw makes the two groups similar in *everything*, even in what you did not measure. Without a draw, the similarity has to be built, and defended.

### Three places for a third variable

Call $T$ the treatment (the coupon), $Y$ the result (the spending) and $Z$ another variable. Draw the arrows: each one means "influences".

![Three places for a third variable](figures/shapes.en.svg)

*The same variable is to be used or ignored depending on the arrows. The data alone does not tell you.*

- **Common cause** (*confounder*). Loyalty makes people receive the coupon and makes them spend. It must be adjusted for, otherwise its effect is mistaken for the coupon's.
- **In between** (*mediator*). The coupon makes people visit the site, and visitors buy. If you compare people with the same visits, you erase the road through which the coupon works.
- **Common effect** (*collider*). Both the coupon and the spending increase the visits. By holding them fixed you create a false link. It is like looking only at famous actors: among them beauty and talent seem to be enemies, because one of the two was enough to become famous.

The practical rule: adjust for what comes **before** the treatment and influences it. Never for what comes after.

### Four roads

| What you know | Method | Assumption to defend |
|---|---|---|
| Why some were treated, and you have that data | Adjustment, *propensity score* | No common cause is missing |
| One group changed and a similar one did not, and you have before and after | Difference-in-differences | They would have grown in the same way |
| The treatment starts beyond a threshold | Discontinuity | Nobody chooses which side to be on |
| Something random pushed towards the treatment | Instrumental variable | That push acts *only* through the treatment |

You build the first three now. The fourth is the most delicate: a classic example is an email fault that, at random, prevented some people from receiving the offer.

### The propensity score

If the common causes are many and continuous, you cannot create a group for each combination. You sum them up in a single number: the probability that that person would receive the treatment,

$$p(x) = P(T = 1 \mid X = x)$$

Then you give more weight to surprises. Someone who had a 10% chance of receiving the coupon and received it represents nine others like them who did not, so they count for $1 / 0.1 = 10$.

## Build it

The data is simulated, for a precise reason: this way you **know the truth** and can see when a method is wrong. With real data it never happens.

### Step 1: the naive comparison

Loyal customers spend 25 euros more and receive the coupon three and a half times as often. The coupon is really worth 4 euros.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 40_000
loyal = rng.random(n) < 0.4                                      # loyal customers buy more anyway
coupon = rng.random(n) < np.where(loyal, 0.7, 0.2)               # and marketing sends them coupons
spend = 30 + 25 * loyal + 4 * coupon + rng.normal(0, 12, n)      # the truth: a coupon adds 4 euros

def difference(y, t): return y[t].mean() - y[~t].mean()

print(f"with a coupon {spend[coupon].mean():.1f}, without {spend[~coupon].mean():.1f}: "
      f"difference {difference(spend, coupon):.1f} euros")
by_lot = rng.random(n) < 0.5                                     # the same month, with a draw
spend_lot = 30 + 25 * loyal + 4 * by_lot + rng.normal(0, 12, n)
print(f"with an A/B test: {difference(spend_lot, by_lot):.1f}")
```
```text
with a coupon 51.4, without 34.9: difference 16.5 euros
with an A/B test: 4.0
```

The plain comparison says 16.5: four times the truth. With 40,000 customers it is a very precise number, and completely wrong. The A/B test finds 4.

### Step 2: comparing like with like

Within the group of loyal customers, those with the coupon and those without resemble each other. We compute the difference in each group and then the average.

```python
def adjusted(y, t, group):
    """Compare like with like inside each group, then average the groups"""
    out = 0.0
    for g in np.unique(group):
        here = group == g; d = difference(y[here], t[here]); out += d * here.mean()
        print(f"  group {g}: {d:+.1f} euros, {here.mean():.0%} of customers")
    return out

print(f"adjusted: {adjusted(spend, coupon, loyal.astype(int)):.1f}")
```
```text
  group 0: +4.0 euros, 61% of customers
  group 1: +4.0 euros, 39% of customers
adjusted: 4.0
```

One variable was enough, the right one. With no model at all.

### Step 3: adjusting too much

"We also have the visits to the site, let us put them in." But the visits come **afterwards**, and depend both on the coupon and on the spending.

```python
visits = rng.poisson(np.clip(2 + 2 * coupon + 0.1 * spend, 0, None))   # a consequence
print("looking inside groups with the same number of visits:")
many = (visits > np.median(visits)).astype(int)
print(f"wrong adjustment: {adjusted(spend, coupon, 2 * loyal + many):.1f}")
```
```text
looking inside groups with the same number of visits:
  group 0: +1.7 euros, 47% of customers
  group 1: -0.4 euros, 13% of customers
  group 2: +2.7 euros, 13% of customers
  group 3: +1.5 euros, 26% of customers
wrong adjustment: 1.5
```

![Four estimates of the same coupon](figures/naive.en.svg)

*Adding a variable made the estimate worse. In one group the effect even looks negative.*

In a model that **predicts**, one more variable usually helps. In a **causal** estimate it can ruin everything. This is why throwing every column into a model and reading the coefficients is not causal inference.

### Step 4: many causes, a single number

Now the coupon depends on age and past spending, which are continuous numbers. We estimate the propensity score and try two methods. The second, which we call `twice_safe`, is known in the literature as *doubly robust*: it joins a prediction and a correction, and works if at least one of the two is right.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

age = rng.uniform(18, 80, n); past = rng.gamma(2, 20, n)         # now the reasons are continuous
p_true = 1 / (1 + np.exp(-(-2.5 + 0.03 * age + 0.02 * past)))
t = rng.random(n) < p_true
y = 10 + 0.2 * age + 0.5 * past + 4 * t + rng.normal(0, 12, n)
X = np.c_[age, past]

p = LogisticRegression().fit(X / 50, t).predict_proba(X / 50)[:, 1]   # chance of a coupon
print(f"scores between {p.min():.2f} and {p.max():.2f}")

def weighted(y, t, p):
    """Whoever was unlikely to be where they are speaks for many: they get more weight"""
    a, b = t / p, ~t / (1 - p); return (a * y).sum() / a.sum() - (b * y).sum() / b.sum()

def twice_safe(y, t, p, X):
    """A prediction plus a correction: right if either the prediction or the score is right"""
    m1, m0 = (LinearRegression().fit(X[g], y[g]).predict(X) for g in (t, ~t))
    return np.mean(m1 - m0 + t * (y - m1) / p - ~t * (y - m0) / (1 - p))

print(f"plain {difference(y, t):.1f}, weighted {weighted(y, t, p):.1f}, "
      f"twice safe {twice_safe(y, t, p, X):.1f}")
p_age = LogisticRegression().fit(X[:, :1] / 50, t).predict_proba(X[:, :1] / 50)[:, 1]
print(f"if nobody wrote down past spending: {twice_safe(y, t, p_age, X[:, :1]):.1f}")
```
```text
scores between 0.12 and 0.99
plain 12.8, weighted 3.9, twice safe 4.0
if nobody wrote down past spending: 11.5
```

![Where the two groups overlap](figures/overlap.en.svg)

*Beyond 90% almost nobody was left without a coupon: there is no one there to compare with.*

Both methods return to 4. Before trusting them always look at the **overlap**: if in one area there are only treated people, the method makes things up. An honest choice is to remove those people and say that the estimate does not concern them.

The last line is the most important of the lesson. If nobody had recorded past spending, the most refined method would say 11.5, with the same confidence. **No calculation can notice a cause that is missing.**

### Step 5: before and after, here and there

A new app arrives only in the shops of the north. It is worth 7. Sales, though, are growing everywhere, and the north was already selling more.

```python
months = np.arange(12); start = 6
north = 100 + 2 * months + rng.normal(0, 0.5, 12) + 7 * (months >= start)    # new app in the north
south = 80 + 2 * months + rng.normal(0, 0.5, 12)                             # growing as well
before, after = months < start, months >= start
print(f"north, after minus before: {north[after].mean() - north[before].mean():.1f}")
print(f"north minus south, after:  {north[after].mean() - south[after].mean():.1f}")
gap = north - south
print(f"difference of differences: {gap[after].mean() - gap[before].mean():.1f}")
print(f"check, inside the months before: {gap[3:6].mean() - gap[:3].mean():+.1f}")
```
```text
north, after minus before: 19.0
north minus south, after:  27.5
difference of differences: 7.6
check, inside the months before: -0.1
```

![Difference-in-differences](figures/twolines.en.svg)

*The dashed line is the north without the app, rebuilt from the trend of the south.*

The two easy comparisons are far off: 19 and 27.5. Difference-in-differences removes both the shared growth and the starting advantage, and gives 7.6. The last line is the check: in the months before, the distance between the two areas was constant. Had it not been, the method was not to be used.

### Step 6: the threshold

From 60 loyalty points up, delivery is free. Someone with 59 points and someone with 60 are practically the same person, apart from the delivery.

```python
points = rng.uniform(0, 100, 8000)                               # from 60 points on: free delivery
free = points >= 60
orders = 2 + 0.05 * points + 1.5 * free + rng.normal(0, 1.5, 8000)

def jump(x, y, cut, width):
    """Two lines, one on each side of the cut. How far apart are they exactly there?"""
    near = np.abs(x - cut) < width; a, b = near & (x < cut), near & (x >= cut)
    left, right = (np.polyfit(x[s] - cut, y[s], 1)[1] for s in (a, b)); return right - left

print(f"everyone: {difference(orders, free):.1f}")
print("near the cut:", {w: f"{jump(points, orders, 60, w):.1f}" for w in (5, 10, 20)})
print("cuts that do not exist:", {c: f"{jump(points, orders, c, 10):.1f}" for c in (30, 45, 80)})
```
```text
everyone: 4.0
near the cut: {5: '1.5', 10: '1.6', 20: '1.5'}
cuts that do not exist: {30: '0.1', 45: '-0.0', 80: '-0.2'}
```

![The jump at the threshold](figures/cut.en.svg)

*Comparing everyone says 4. The jump at the threshold, the true one, is 1.5.*

Two checks make the result believable: it does not change when you widen the window, and at made-up thresholds there is no jump. But be careful about **who** it concerns: people with around 60 points. About those with 10 we know nothing.

### Step 7: who does it work on?

The last question, perhaps the most useful. This time there is a real experiment, but the effect varies: 9 euros for the young, nothing for the others, something less for those who already spend a lot. The coupon costs 2 euros. We train two models, one on those who received it and one on those who did not: the difference between the two predictions is the estimated effect on each.

```python
from sklearn.ensemble import GradientBoostingRegressor

m = 12_000; age = rng.uniform(18, 80, m); past = rng.gamma(2, 20, m); Z = np.c_[age, past]
t = rng.random(m) < 0.5                                          # a real experiment
gain = np.where(age < 35, 9.0, 0.0) - 3.0 * (past > 60)          # it works on the young only
bought = 10 + 0.5 * past + gain * t + rng.normal(0, 10, m)
tr, te = slice(0, 8000), slice(8000, None)
fit = lambda g: GradientBoostingRegressor(max_depth=2, n_estimators=80, random_state=0).fit(
    Z[tr][g], bought[tr][g])
guess = fit(t[tr]).predict(Z[te]) - fit(~t[tr]).predict(Z[te])   # with minus without

def profit(send, price=2.0): return np.where(send, gain[te] - price, 0).sum()

best = guess > 2.0; most = past[te] >= np.quantile(past[te], 1 - best.mean())
for name, send in (("everyone", np.full(4000, True)), ("those who spend most", most),
                   ("those it changes", best)):
    print(f"coupon to {name:21} {send.mean():4.0%} of people, {profit(send):+8,.0f} euros")
```
```text
coupon to everyone              100% of people,     -677 euros
coupon to those who spend most   29% of people,   -2,044 euros
coupon to those it changes       29% of people,   +6,758 euros
```

![Four kinds of customer](figures/four.en.svg)

*A model that predicts who will buy does not tell the first column from the second.*

Sending it to everyone loses money. Sending it to the best customers, as marketing did, loses even more: they would buy anyway. Choosing by effect, with the same number of coupons, earns almost 7,000 euros. These are called **uplift** models.

Run it: `python learn.py run 48`.

## In production

### The procedure, in five steps

1. **Write the question as an experiment.** Who, what, compared with what, measured when? If you cannot describe the A/B test you would run, the question is not clear.
2. **Draw the arrows** with those who know the process. Who decided the treatment, looking at which data?
3. **Choose the method** and write the assumption in a sentence that even someone who is not a statistician can understand.
4. **Estimate, with a range.** The simplest way is the bootstrap: repeat the whole calculation on customers drawn again at random.
5. **Try to prove yourself wrong.** It is the part that convinces.

### Attempts at disproof

| Test | What you do | What you hope for |
|---|---|---|
| Pretend treatment | You assign the coupon at random in the data | Zero effect |
| Impossible result | You measure the effect on spending *the year before* | Zero effect |
| Hidden cause | You add an invented variable, stronger and stronger | The effect holds until it becomes implausible |
| Another period, another threshold | You repeat where nothing happened | Zero effect |

The second is the most powerful: a coupon in March cannot change spending in January. If your method says it does, the groups were different from the start.

### A library

```python
from dowhy import CausalModel

model = CausalModel(
    data=customers, treatment="coupon", outcome="spend",
    common_causes=["age", "past_spend", "loyal"],      # decided with marketing, not by an algorithm
)
question = model.identify_effect(proceed_when_unidentifiable=False)
effect = model.estimate_effect(question, method_name="backdoor.propensity_score_weighting")
print(effect.value)

for test in ("placebo_treatment_refuter", "random_common_cause", "data_subset_refuter"):
    print(model.refute_estimate(question, effect, method_name=test))
```

For effects that change from person to person there are EconML and CausalML. They do the sums, not the assumptions.

### Where it is needed in machine learning

- **Recommendations.** A video clicked because it was at the top is not necessarily interesting. The position is a common cause, and you correct it with the same $1/p$ weights.
- **Offline evaluation.** How much would the new policy have earned, using data collected with the old one? It is the same calculation, and it requires having saved the probabilities with which choices were made.
- **After a release.** "Since the new model arrived, sales have gone up." And December arrived in the same week.
- **Models that act.** If a bank refuses a loan, it will never know whether it would have been paid back. Future data is chosen by today's model.

### How you tell it

Not "the effect is 4 euros", but: *"We estimate between 3.2 and 4.8 euros. The result depends on marketing having chosen only by age and spending. Carla confirmed this to us. If there were another criterion as strong as age, the effect could drop to 2. To be sure we propose a two-week test on 5% of customers."*

The last sentence is often the best decision: causal inference also serves to choose **which** experiment is worth running.

## Where it breaks

- **Reading coefficients as causes.** The importance of a variable in a model, or its SHAP value, says how useful it is for predicting. Not what happens if you change it.
- **Selecting afterwards.** "Let us look only at those who opened the email." Those who open are already different, and you have just chosen based on a consequence.
- **Enormous weights.** A person with $p = 0.001$ counts as a thousand. Cut the extreme weights, or remove those with no comparison, and say so.
- **A single pair of areas.** With one north and one south, any local event looks like the effect. More areas and more periods make the result more solid.
- **The threshold people can get round.** If customers know there is a prize at 60 points, they order a pen to get there. Check whether there is a suspicious crowd just above the threshold.
- **Looking for the method that gives the desired number.** With ten variants one will say yes. Write the plan before looking at the results.
- **Carrying the result elsewhere.** An effect measured on thirty-year-olds in Milan in December holds for them, in December.

## Key terms

| Term | What it means |
|---|---|
| Treatment | The action whose effect you want to measure |
| Counterfactual | What would have happened without the action |
| Confounder | A common cause of the treatment and the result |
| Mediator | A stage between the treatment and the result |
| Collider | A common effect: holding it fixed creates false links |
| Propensity score | The probability of receiving the treatment |
| Overlap | Every kind of person appears in both groups |
| Doubly robust | A method that is right if at least one of its two models is |
| Difference-in-differences | The change here minus the change there |
| Discontinuity | The jump measured around a threshold |
| Uplift | The effect of the treatment on a single person |

## Exercise: Estimating an effect without an experiment

Write the methods that separate the true effect from the differences at the start.

- **`adjust`** compares treated and untreated inside each group and averages over the people. *Hint: if one of the two is missing in a group, skip it and also return the share of people left out.*
- **`ipw`** uses the propensity score weights, cutting the extreme ones. *Hint: limit `p` between `clip` and `1 - clip`, then divide each sum by the sum of its weights.*
- **`did`** computes the difference-in-differences.
- **`rdd`** measures the jump at a threshold with two lines. *Hint: centre x on the threshold, so the jump is the difference between the two intercepts.*
- **`to_adjust`** reads a drawing of arrows and says which variables are common causes, directly or through other variables. *Hint: look for ancestors of the treatment that reach the result without going through the treatment.*
- **`uplift_profit`** computes the gain if the coupon goes to those whose estimated effect is above its cost.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 48
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **A range.** Compute the uncertainty of `twice_safe` in step 4 with the bootstrap. *Hint: 200 times, draw the rows again with `rng.integers(0, n, n)` and redo everything, propensity score included.*
2. **The hidden cause.** In step 4 add a variable that influences both coupon and spending, but do not give it to the method. How strong must it be to halve the estimated effect? *Hint: multiply its weight by 0.5, 1, 2 and draw the curve.*
3. **Different trends.** In step 5 make the north grow by 2.5 a month and the south by 2. What does the check on the months before say? How wrong is the estimate? *Hint: look at the distance month by month, not only at the average.*
4. **A real case.** Find in the newspapers a headline such as "people who do X live longer". *Hint: draw the arrows, list three common causes and write which data you would need for each.*

**Done when** you have estimated an effect on non-experimental data, you have a drawing of the arrows discussed with someone who knows the process, a range, at least two attempts at disproof, and a sentence saying under which conditions the result would be false.

## Check your understanding

**1. Those who receive the coupon spend 16.5 euros more. What can you conclude?**

- **A.** The coupon is worth 16.5 euros
- **B.** The coupon is useless
- **C.** Nothing yet: first you must know who received it and why

<details>
<summary>Answer</summary>

**C.** Marketing sent it to loyal customers, who spend more anyway. The true effect was 4 euros.

</details>

**2. Which variable must NOT be used to adjust the comparison?**

- **A.** The visits to the site after receiving the coupon
- **B.** The customer's age
- **C.** The previous year's spending

<details>
<summary>Answer</summary>

**A.** The visits are a consequence of the coupon. Holding them fixed erases part of the effect, or creates a link that is not there.

</details>

**3. What must be true for difference-in-differences to work?**

- **A.** The two areas must have the same sales
- **B.** Without the change, the two areas would have grown in the same way
- **C.** The change must be large

<details>
<summary>Answer</summary>

**B.** The levels can differ, the trends cannot. You check it on the months before, but you can never prove it completely.

</details>

**4. You have adjusted for all the variables you own. Is the estimated effect the true one?**

- **A.** Yes, if the model is powerful enough
- **B.** Only if no important common cause is missing, and the data cannot tell you
- **C.** Yes, if there are at least 10,000 customers

<details>
<summary>Answer</summary>

**B.** More data makes a wrong number more precise. You need to know how the decisions were made.

</details>

**5. You have a budget for 1,000 coupons. Who do you send them to?**

- **A.** To those most likely to buy
- **B.** To those who have always bought the most
- **C.** To those who change their behaviour because of the coupon

<details>
<summary>Answer</summary>

**C.** Those who buy anyway only receive a discount. It is the difference between predicting a purchase and predicting an effect.

</details>

## Go deeper

- [Causal inference for the brave and true (free book)](https://matheusfacure.github.io/python-causality-handbook/landing-page.html)
- [DoWhy: causal inference in Python](https://www.pywhy.org/dowhy/)
- [The Effect, by Nick Huntington-Klein (free book)](https://theeffectbook.net/)

---

[← 47. A/B tests: does the new model really help?](../47-ab-testing/README.md) &nbsp;·&nbsp; [49. Drift: noticing that the world has changed →](../49-drift-monitoring/README.md)
