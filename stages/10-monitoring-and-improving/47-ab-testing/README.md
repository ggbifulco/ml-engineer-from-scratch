[ML Engineer from scratch](../../../README.md) / [Monitoring and improving](../README.md)

# A/B tests: does the new model really help?

A more accurate model can earn less. The only way to know is to try it on half of the users. You learn to do it well: how many people you need, how long to wait and how not to fool yourself.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/47-ab-testing/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/ab-testing)

## Why you need it

You have a new model that ranks the products of an online shop. On past data it is clearly better. You publish it on a Monday and sales go up 6%. Is it thanks to you?

That week there were also the sales. And it was cold. And the competitor's site was broken. Comparing "before" and "after" does not let you separate your model from everything else.

The **A/B test** solves the problem elegantly: in the **same** week half of the users, chosen at random, see the old version (A), the other half the new one (B). Sales, cold and competitors hit both groups in the same way. The only difference is the model.

It is the same principle as drug trials. And as there, it is easy to go wrong in ways that look reasonable. In this lesson you will see:

- how to assign users in a stable way;
- how many you need, before starting;
- why two identical versions can look different;
- what peeking at the results every day costs;
- how to get the same precision with a third of the users.

## How it works

### First of all, four written decisions

Before showing the new version to anyone, write down:

1. **the hypothesis**: "more relevant results make people buy more";
2. **one main metric**, only one, for example the share of visitors who buy (**conversion**);
3. **the guardrail metrics**, which must not get worse: speed, returns, unsubscriptions;
4. **the duration**, computed, not improvised.

After seeing the numbers it is too late: any result would find its justification.

### Assigning without remembering

Each user must always see the same version. Instead of saving a list, you use the hash, as in the previous lessons: a calculation that turns the user's code into a number between 0 and 1. Below 0.5 they go to B.

![The user's number decides the version](figures/split.en.svg)

*No list to keep: repeating the calculation gives the same answer.*

The hash also includes the **name of the experiment**. Otherwise the same people would always end up together in group B of every test, and the effects would mix.

### A difference and its uncertainty

If in A a share $p_A$ of $n_A$ users buys and in B a share $p_B$ of $n_B$, the effect is $p_B - p_A$. The 95% interval is

$$
(p_B - p_A) \;\pm\; 1.96 \sqrt{\frac{p_A(1-p_A)}{n_A} + \frac{p_B(1-p_B)}{n_B}}
$$

Under the root are the two standard errors you know from the statistics lesson, added together. With more users the denominators grow and the interval shrinks.

![The interval shrinks with more users](figures/intervals.en.svg)

*The real effect is always the same, one point. With 500 users the interval contains both disaster and triumph.*

### How many users you need

You have already seen the formula in statistics: to notice a difference $d$ starting from a conversion $p$ you need, in each group, about

$$
n \approx \frac{16 \, p \, (1 - p)}{d^2}
$$

The 16 comes from two usual choices: accepting 5% of false successes and having an 80% probability of noticing an effect that is really there. The latter is called the **power** of the test.

![How many users each effect needs](figures/needed.en.svg)

*$d$ is squared: looking for half the effect costs four times as much.*

Divide the number by the daily visitors and you get the duration. If it comes to more than a month or two, the effect you are looking for is too small for your traffic: you need a bolder change, or a more sensitive metric.

### When someone is missing

If you asked for half and half and find 20,000 on one side and 17,244 on the other, something made people disappear. It is called **sample ratio mismatch** (SRM). Using percentages is not enough, because the missing ones are not just anyone.

![Who is left after a slow page](figures/lost.en.svg)

*B's page is slow. Loyal customers wait, occasional ones leave before being recorded. Those who stay buy more, but not because B is better.*

### The price of peeking

The 5% of false successes holds if you look **once**, at the end. If you look every day and stop as soon as the result is significant, you give chance twenty opportunities instead of one.

![Fourteen tests with no difference](figures/peeking.en.svg)

*Each line is a test between two identical versions. Many never cross the limit, but the red ones do at least once.*

### Removing the noise you already know

Customers differ a lot: some spend 5 euros and some 200. This variety hides an effect of one euro. But how much each one spends **you already knew** from the month before. The **CUPED** method removes from the metric $y$ the part that can be predicted from the earlier spend $x$:

$$
y' = y - \theta \, (x - \bar{x})
\qquad
\theta = \frac{\text{cov}(x, y)}{\text{var}(x)}
$$

$\text{var}(x)$ is the variance, which you already know. $\text{cov}(x, y)$ is the **covariance**: for each customer you multiply the distance of $x$ from its average by that of $y$ from its own, then take the average of the products. It is positive when the two quantities rise together; divided by the two standard deviations it becomes the correlation.

$\theta$ (theta) is the slope of the line that links yesterday's spend to today's, the same as in linear regression. The effect of B stays intact, because $x$ was measured **before** the test, so B cannot have changed it.

![The same test with and without CUPED](figures/cuped.en.svg)

*Above, nothing can be said. Below, with the same people, zero is outside the interval.*

## Build it

### Step 1: assigning the users

A hash of the experiment name and the user code, turned into a number between 0 and 1. The `16` in `int(code, 16)` says the text is written in base 16.

```python
import hashlib, math
import numpy as np
rng = np.random.default_rng(0)

def assign(user, experiment, share=0.5):                   # same user, always the same answer
    code = hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:8]
    return "B" if int(code, 16) / 2 ** 32 < share else "A"

print("user 7:", [assign(7, "new-ranking") for _ in range(4)])
one = [assign(u, "new-ranking") for u in range(20_000)]
two = [assign(u, "red-button") for u in range(20_000)]
print("in B:", one.count("B"), "of 20000")
both = sum(a == b == "B" for a, b in zip(one, two))
print(f"of those in B here, {both / one.count('B'):.0%} are in B in the other test too")
```
```text
user 7: ['A', 'A', 'A', 'A']
in B: 9977 of 20000
of those in B here, 50% are in B in the other test too
```

User 7 is always in A. The split is almost perfect, 9,977 out of 20,000. And those in B here have a 50% probability of being in B in the other test: the two experiments can run together without disturbing each other.

### Step 2: reading a result

`analyse` computes effect, margin and p-value. Version B is **really** better, 11% against 10%, and we know it because we decided so.

```python
def analyse(bought_a, n_a, bought_b, n_b):
    a, b = bought_a / n_a, bought_b / n_b
    se = math.sqrt(a * (1 - a) / n_a + b * (1 - b) / n_b)  # standard error of the difference
    p = math.erfc(abs(b - a) / se / math.sqrt(2))          # how often chance alone does this much
    return b - a, 1.96 * se, p

for n in (500, 5000, 50_000):                              # B is really better: 10% against 11%
    effect, margin, p = analyse(rng.binomial(n, 0.10), n, rng.binomial(n, 0.11), n)
    print(f"{n:6d} per group: {effect:+.1%} ± {margin:.1%}   p = {p:.3f}")
```
```text
   500 per group: +2.6% ± 4.0%   p = 0.197
  5000 per group: +0.0% ± 1.2%   p = 0.948
 50000 per group: +1.0% ± 0.4%   p = 0.000
```

With 500 users the effect looks like 2.6 points: almost three times the real one. With 5,000 it looks like nothing. Only with 50,000 is the number right and zero outside the interval.

Two lessons in one table. **"Not significant" does not mean "no effect"**: it means we have not looked enough. And small tests, when they find something, tend to **exaggerate** it.

### Step 3: how many users, and the check

We compute the number with the formula, then repeat each test 3,000 times to see how often the effect is found.

```python
def users_needed(p, d): return math.ceil(16 * p * (1 - p) / d ** 2)   # in each group

for d in (0.02, 0.01, 0.005):
    n = users_needed(0.10, d)
    found = np.mean([analyse(rng.binomial(n, 0.10), n, rng.binomial(n, 0.10 + d), n)[2] < 0.05
                     for _ in range(3000)])
    print(f"from 10% to {0.10 + d:.1%}: {n:6d} users per group, found {found:.0%} of the times")
```
```text
from 10% to 12.0%:   3601 users per group, found 78% of the times
from 10% to 11.0%:  14401 users per group, found 81% of the times
from 10% to 10.5%:  57601 users per group, found 80% of the times
```

Around 80% in all three cases, as promised. But notice the rest: even with a well designed test, **one time in five** a real improvement goes unnoticed. And for half a point you need 57,601 people per group.

### Step 4: two identical versions that look different

A and B are the same shop. 30% of the customers are loyal and buy often. B's page is slow, and one occasional visitor in five leaves before the system records them.

```python
def split_p(n_a, n_b):                                     # does the 50/50 split really look 50/50?
    return math.erfc(abs(n_a - n_b) / math.sqrt(n_a + n_b) / math.sqrt(2))

loyal = rng.random((2, 20_000)) < 0.3                      # A and B are identical: same shop
bought = rng.random((2, 20_000)) < np.where(loyal, 0.25, 0.03)
waited = loyal[1] | (rng.random(20_000) > 0.2)             # B is slow: some occasional ones leave
for name, b in (("everybody", bought[1]), ("those we recorded", bought[1][waited])):
    effect, margin, p = analyse(bought[0].sum(), 20_000, b.sum(), len(b))
    print(f"{name:17s} 20000/{len(b)}, effect {effect:+.1%} ± {margin:.1%}, "
          f"split check p = {split_p(20_000, len(b)):.4f}")
```
```text
everybody         20000/20000, effect -0.3% ± 0.6%, split check p = 1.0000
those we recorded 20000/17244, effect +0.7% ± 0.6%, split check p = 0.0000
```

Counting everyone, no difference: −0.3 ± 0.6. Counting only those recorded, B seems to win: +0.7 ± 0.6, significant. It is false: B is the same, and slower too.

The only sign is in the last column. With a half-and-half split the probability of finding 20,000 against 17,244 by chance is practically zero. Rule: if that number is below 0.001, **do not read the result**. Look for the fault.

### Step 5: looking every day

4,000 tests between identical versions. We count how often you stop and shout success, looking once, twice, five or twenty times.

```python
def false_alarms(looks, days=20, per_day=700, tests=4000): # A and B are IDENTICAL
    a = rng.binomial(per_day, 0.1, (tests, days)).cumsum(1)
    b = rng.binomial(per_day, 0.1, (tests, days)).cumsum(1)
    n = per_day * np.arange(1, days + 1)
    rate = (a + b) / (2 * n)
    z = np.abs(a - b) / n / np.sqrt(rate * (1 - rate) * 2 / n)
    when = np.linspace(days / looks, days, looks).round().astype(int) - 1
    return (z[:, when] > 1.96).any(1).mean()               # stops at the first "significant" day

for looks in (1, 2, 5, 20):
    print(f"looking {looks:2d} times: {false_alarms(looks):.0%} of false discoveries")
```
```text
looking  1 times: 5% of false discoveries
looking  2 times: 9% of false discoveries
looking  5 times: 13% of false discoveries
looking 20 times: 24% of false discoveries
```

From 5% to **24%**. Whoever looks every day declares a success that does not exist one time in four.

You can look at the results to check that nothing is broken. You cannot **decide** based on them. If you really need to stop earlier, there are methods made for it, **sequential tests**, which raise the limit to make up for the extra looks.

### Step 6: CUPED

6,000 customers per group. B really makes people spend **one euro more**. `np.cov(...)[0, 1]` is the covariance between the two amounts.

```python
def cuped(now, before):                                    # removes what we already knew
    theta = np.cov(now, before)[0, 1] / before.var(ddof=1)
    return now - theta * (before - before.mean())

n = 6000
before = rng.gamma(2, 20, 2 * n)                           # euros spent the month before
now = 0.8 * before + rng.normal(10, 15, 2 * n)
now[n:] += 1.0                                             # B makes people spend one euro more
for name, y in (("as it is", now), ("with cuped", cuped(now, before))):
    effect, se = y[n:].mean() - y[:n].mean(), math.sqrt(y[:n].var() / n + y[n:].var() / n)
    print(f"{name:10s} {effect:+.2f} ± {1.96 * se:.2f} euros")
print(f"same precision with {1 - np.corrcoef(now, before)[0, 1] ** 2:.0%} of the users")
```
```text
as it is   +0.12 ± 0.97 euros
with cuped +0.66 ± 0.54 euros
same precision with 31% of the users
```

Without correction: +0.12 ± 0.97, so we do not even know the sign. With CUPED: +0.66 ± 0.54. Zero is outside, and the real euro is inside the interval.

The last line translates the gain: the same precision could be had with **31%** of the users. A ten-week test would take just over three. It works better the more the past resembles the present. For new customers, with no past, it does not help.

### Step 7: too many metrics

Again no difference between A and B, but we look at twenty metrics together.

```python
def lucky(metrics, limit, tests=20_000):                   # again no difference between A and B
    z = np.abs(rng.normal(size=(tests, metrics)))
    return (z > limit).any(1).mean()

for metrics, limit in ((1, 1.96), (20, 1.96), (20, 3.02)): # 3.02 corresponds to p = 0.05 / 20
    print(f"{metrics:2d} metrics, limit {limit}: a false success in {lucky(metrics, limit):.0%}")
```
```text
 1 metrics, limit 1.96: a false success in 5%
20 metrics, limit 1.96: a false success in 64%
20 metrics, limit 3.02: a false success in 5%
```

With twenty metrics a false success appears **almost two times out of three**. Two remedies. The first is choosing a single main metric beforehand. The second, if you really need twenty, is being stricter with each: dividing 0.05 by 20. It is called the **Bonferroni correction**, and brings the risk back to 5%.

Run it: `python learn.py run 47`.

## In production

### The life of a test

| Phase | What you do |
|---|---|
| Before | Hypothesis, main metric, guardrails, duration. All in writing |
| Rehearsal | An **A/A test**: two groups, same version. It must say "no difference" |
| Launch | 1% of the users for a few hours, to find faults |
| During | You check errors, speed and the split of the groups. You do not decide |
| End | You read the interval of the main metric, then the guardrails |
| After | You write down the decision, even when the test found nothing |

Make the test last **whole** weeks: people behave differently on Saturday and on Tuesday.

### Deciding with an interval

Suppose changing model is worth it only if conversion rises by at least 0.3 points, to cover the extra cost.

| Interval | Decision |
|---|---|
| From +0.4 to +1.2 | Publish: even in the worst case it is worth it |
| From +0.1 to +0.2 | It is better, but not enough. Leave it as it is |
| From −0.5 to +1.5 | You do not know. You need more data |
| From −0.9 to −0.2 | It gets worse. Keep the old one and try to understand why |

With the p-value alone the first two rows would look the same.

### The enthusiasm of the first days

A novelty attracts clicks because it is new. It is the **novelty effect**, and it fades. The opposite exists too: those used to the old version are slower at first. Look at the effect week by week: if it falls, wait for it to settle.

### When an A/B test is not suitable

- **Users influence each other.** In a taxi app, if group B books more cars, fewer are left for A. You then split by city or by time slot.
- **There is little traffic.** With 200 visitors a day it will take months. Better to talk to ten customers.
- **The possible damage is serious.** You do not try a medical model at random on half of the patients. First you need shadow mode, expert review and precise rules.
- **The effect arrives after a year.** Choose a nearby metric that anticipates it, and check now and then that it really does.

## Where it breaks

**The user changes group.** They open the site from the phone and then from the computer, with two different codes, and see both versions. Use a code tied to the account, when there is one.

**You count visits instead of people.** Whoever comes back twenty times weighs twenty times, and their visits resemble one another. The interval comes out too narrow. The unit of analysis must be the same as that of assignment: the user.

**You also count those who saw nothing.** If the novelty is at the bottom of the page and only 10% get there, the others water down the effect. Record who reaches that point, in **both** groups and with the same code.

**You dig until you find something.** "It does not work, but it works for women over 40 on Wednesdays". With enough groups you always find something. It is an idea for a **new** test, not a result.

**You leave out the tests that went badly.** A test stopped after two days because it was going badly stays out of the report, and the good ones go in. The overall picture becomes false. Record them all.

**The easy metric replaces the right one.** More clicks, but also more returns. Without guardrail metrics you would have celebrated.

## Key terms

| Term | What it means |
|---|---|
| A/B test | Comparing two versions at the same time, on groups chosen at random |
| Conversion | The share of visitors who do what you hoped |
| Guardrail metric | A measure that must not get worse |
| Power | The probability of noticing an effect that is there |
| Sample ratio mismatch | Groups of a different size from the planned one: the sign of a fault |
| Peeking | Looking at the results all the time and stopping when it suits you |
| Sequential test | A method that lets you look several times without fooling yourself |
| CUPED | Removing from the metric what could already be predicted before the test |
| A/A test | Two groups with the same version, to test the system |
| Novelty effect | The passing interest in something new |

## Exercise: Reading an A/B test without being fooled

The three functions you use, in this order, when a test ends.

- **`ratio_mismatch_p`** checks that the two groups have the planned size. It returns the probability of finding such an unbalanced split by chance: below 0.001 the test is broken and must not be read. *Hint: out of `n` users you expect `n * share_b` in B, with standard deviation `sqrt(n * share_b * (1 - share_b))`. Then `math.erfc(abs(z) / sqrt(2))`.*
- **`cuped`** removes from the metric the part already predictable from what each user did before the test. *Hint: it is the formula of the lesson. If `before` is the same for everyone the variance is zero: return the metric as it is.*
- **`effect`** computes the difference between the averages and its interval. *Hint: variances with `ddof=1`, each divided by the number of users in its group, then the root of the sum.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 47
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Conversion of 5%, you want to notice one more point. How many users per group? With 2,000 visitors a day in all, how many days? *Hint: $16 \cdot 0.05 \cdot 0.95 / 0.01^2 = 7{,}600$; two groups, so 15,200 people.*
2. **An A/A test.** Use `analyse` on two identical groups, 1,000 times. How often is the p-value below 0.05? *Hint: it should be about 5%. If it is much more, the code has a mistake.*
3. **Unequal groups.** Assign only 10% of the users to B and adapt `split_p`. *Hint: the expected value of B is `n * share`, and the standard deviation is the root of `n * share * (1 - share)`.*
4. **How much the past matters.** In step 6 change 0.8 to 0.2, so that the earlier spend says little. How much does CUPED still help? *Hint: look at the last line, the one with the squared correlation.*

**Done when** you write a one-page plan for a real test (hypothesis, metric, guardrails, computed duration, decision rule) and another person, reading only that, makes the same decision as you in front of three made-up intervals.

## Check your understanding

**1. The new model has a higher AUC. Why run an A/B test anyway?**

- **A.** Because AUC says how well it predicts, not whether users behave better
- **B.** Because AUC is almost always computed wrongly
- **C.** No need, AUC is enough

<details>
<summary>Answer</summary>

**A.** A model can predict better things the user would have done anyway, or be slower and drive them away.

</details>

**2. You decided the test would last 14 days. On day five the difference is significant. What do you do?**

- **A.** You stop and publish B
- **B.** You extend the test to 30 days
- **C.** You go on to day 14, as decided

<details>
<summary>Answer</summary>

**C.** Stopping at the first good day raises false successes from 5% to 24%, as the simulation shows.

</details>

**3. You should have had 20,000 users per group. You have 20,000 in A and 17,244 in B. How do you read the result?**

- **A.** You compare percentages: they already account for the difference
- **B.** You do not read it: first you find out where the missing ones went
- **C.** You remove 2,756 random users from A

<details>
<summary>Answer</summary>

**B.** The missing ones did not vanish at random. In the lesson two identical versions look different for exactly this reason.

</details>

**4. You want to notice an improvement half as large. How many more users do you need?**

- **A.** Twice as many
- **B.** Four times as many
- **C.** Half as many

<details>
<summary>Answer</summary>

**B.** In the formula the difference is squared: halving it multiplies the users by four.

</details>

**5. You look at 20 metrics and one improves significantly. What do you conclude?**

- **A.** That B works on that metric
- **B.** That you need 20 more metrics
- **C.** Little: with 20 metrics a false success happens almost two times out of three

<details>
<summary>Answer</summary>

**C.** That is why you choose one main metric beforehand. The others help you understand, not decide.

</details>

## Go deeper

- [Evan Miller: How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html)
- [Microsoft: Improving the Sensitivity of Online Controlled Experiments (CUPED)](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)
- [Spotify: Choosing a Sequential Testing Framework](https://spotify.engineering/2023/03/choosing-sequential-testing-framework-comparisons-and-discussions/)

---

[← 46. ML platforms in the cloud: SageMaker, Azure ML and the model registry](../../09-the-cloud/46-ml-platforms-cloud/README.md) &nbsp;·&nbsp; [48. Causal inference: measuring an effect without an A/B test →](../48-causal-inference/README.md)
