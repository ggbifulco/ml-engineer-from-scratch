[ML Engineer from scratch](../../../README.md) / [Keeping it alive](../README.md)

# A/B testing for models

Sample size, guardrail metrics and statistical traps.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/23-ab-testing/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/ab-testing)

## Why you need it

A model can improve every offline metric and change nothing for users, or make things worse. Only an experiment with random assignment separates the model's effect from season, advertising and luck.

## How it works

Before starting write four lines: hypothesis, main metric, smallest effect you care about, duration. From these you get the **sample**: for a base conversion `p` and an absolute effect `d`, about `16 · p(1-p) / d²` users per group (5% significance, 80% power).

During the test:
- assign by **user** with a hash, so each person always sees the same version;
- watch **guardrail metrics**: latency, complaints, revenue;
- check that the split between groups is the planned one. If not, the test is broken and the results are void.

At the end report an **interval**, not just a verdict.

## Build it

Sample size, analysis, and a simulation showing the harm done by peeking every day.

```python
import hashlib, math
import numpy as np
rng = np.random.default_rng(0)

def assign(user, experiment, share=0.5):                 # stable, and independent across experiments
    h = int(hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:8], 16)
    return "B" if h / 2 ** 32 < share else "A"

def sample_size(p, d): return math.ceil(16 * p * (1 - p) / d ** 2)

def analyse(ca, na, cb, nb):
    pa, pb = ca / na, cb / nb
    pooled = (ca + cb) / (na + nb)
    z = (pb - pa) / math.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
    p = math.erfc(abs(z) / math.sqrt(2))
    half = 1.96 * math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    return pb - pa, half, p

n = sample_size(0.10, 0.01)
print(f"to detect 10% -> 11% you need {n} users per group; for 10% -> 10.5%, {sample_size(0.10, 0.005)}")

groups = [assign(u, "ranker-v2") for u in range(2 * n)]
na, nb = groups.count("A"), groups.count("B")
srm = math.erfc(abs(na - nb) / math.sqrt(na + nb) / math.sqrt(2))
print(f"split {na}/{nb}, sample ratio check p={srm:.2f} ({'ok' if srm > .001 else 'BROKEN'})")
d, half, p = analyse(rng.binomial(na, .10), na, rng.binomial(nb, .11), nb)
print(f"effect {d:+.2%} ± {half:.2%}, p={p:.4f}")

def false_alarm(peek, days=20, per_day=700, runs=2000):  # A and B are IDENTICAL here
    a = rng.binomial(per_day, .1, (runs, days)).cumsum(1); b = rng.binomial(per_day, .1, (runs, days)).cumsum(1)
    m = per_day * np.arange(1, days + 1); pool = (a + b) / (2 * m)
    z = np.abs(b - a) / m / np.sqrt(pool * (1 - pool) * 2 / m)
    return ((z > 1.96).any(1) if peek else z[:, -1] > 1.96).mean()
print(f"false alarms: one look {false_alarm(False):.0%}, looking daily {false_alarm(True):.0%}")
```

Look closely at the result: the effect **exists** (we put it there) yet the p-value sits just above 0.05. With 80% power that happens one time in five. "Not significant" does not mean "no effect": this is why you report the interval.

Run it: `python learn.py run 23`. On a laptop CPU it prints (times will differ):

```text
to detect 10% -> 11% you need 14401 users per group; for 10% -> 10.5%, 57601
split 14468/14334, sample ratio check p=0.43 (ok)
effect +0.71% ± 0.71%, p=0.0508
false alarms: one look 5%, looking daily 25%
```

## In production

Run the test for whole weeks: Monday is not like Saturday. If you need to look often, use **sequential** methods designed for it. With little traffic prefer more sensitive metrics or techniques like CUPED, which subtract the user's earlier behaviour. For ranking systems *interleaving* needs far fewer users.

## Where it breaks

- **Twenty metrics, one significant.** At 5% that is exactly what chance gives you.
- **Groups that affect each other.** In a marketplace stock sold to B is missing for A. Split by city or period.
- **Novelty effect.** Clicks rise because it is different, then settle back. Look at the trend week by week.

## Exercise: Same test, half the users

Users who spent a lot last month will spend a lot this month, with or without your change. CUPED removes that predictable part and shrinks the interval for free. Before trusting any result, though, check that the split itself is not broken.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 23
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Write a full A/B test plan for a model you know. **Done when** it contains sample, duration, stopping rule and what you will do in each of the three outcomes: better, worse, uncertain.

## Check your understanding

**1. You want to detect an effect half the size. How many more users?**

- **A.** About 4 times as many
- **B.** Twice as many
- **C.** The same

<details>
<summary>Answer</summary>

**A.** Sample size grows with the inverse square of the effect.

</details>

**2. You check the p-value daily and stop as soon as it drops below 0.05. What happens?**

- **A.** Nothing, it is correct
- **B.** False positives rise well above 5%
- **C.** The test becomes too strict

<details>
<summary>Answer</summary>

**B.** Each look is another chance to be fooled by randomness.

</details>

## Go deeper

- [Evan Miller: How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html)
- [Trustworthy Online Controlled Experiments](https://experimentguide.com/)

---

[← 22. Training-serving skew](../../05-from-model-to-system/22-training-serving-skew/README.md) &nbsp;·&nbsp; [24. Drift: noticing the world has changed →](../24-drift-monitoring/README.md)
