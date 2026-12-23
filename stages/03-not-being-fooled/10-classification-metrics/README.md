[ML Engineer from scratch](../../../README.md) / [Not being fooled](../README.md)

# Metrics that answer the right question

Precision, recall, ROC and PR: choose the number before the model.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/10-classification-metrics/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/classification-metrics)

## Why you need it

You optimise what you measure. A metric chosen by habit has a team spending months improving a number the business does not care about. Choosing the metric is a conversation with whoever will use the model, and it comes before training.

## How it works

Everything comes from four counts: true and false positives, true and false negatives.

- **Precision**: of those flagged, how many are real? Matters when each alarm costs work.
- **Recall**: of the real ones, how many did I find? Matters when missing one is serious.
- **F1**: harmonic mean of the two, useful only if they truly weigh the same.
- **ROC AUC**: the chance that a positive scores above a negative. It ignores prevalence, and with rare classes can look superb while precision is dreadful.
- **Average precision** (PR area): it follows prevalence and is more honest on rare classes.

Always add a **guardrail metric**: the worst result among the subgroups that matter.

## Build it

The very same model scored with positives at 50% and at 1%: ROC AUC does not move, precision collapses.

```python
import numpy as np
rng = np.random.default_rng(0)

def roc_auc(y, s):                                       # via ranks: P(score_pos > score_neg)
    r = np.empty(len(s)); r[s.argsort()] = np.arange(1, len(s) + 1)
    p = y.sum(); n = len(y) - p
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)

def average_precision(y, s):
    y = y[s.argsort()[::-1]]
    precision = y.cumsum() / np.arange(1, len(y) + 1)
    return precision[y == 1].mean()                      # mean precision at each hit

def at_threshold(y, s, t):
    f = s >= t; tp = (f & (y == 1)).sum()
    return tp / max(f.sum(), 1), tp / y.sum()

def population(n, rate):
    y = (rng.random(n) < rate).astype(int)
    return y, rng.normal(size=n) + 2 * y                 # same separation whatever the rate

for rate in (0.5, 0.01):
    y, s = population(100_000, rate)
    p, r = at_threshold(y, s, 1.0)
    print(f"positives {rate:4.0%}: ROC AUC {roc_auc(y, s):.3f}  AP {average_precision(y, s):.3f}  "
          f"precision {p:.2f}  recall {r:.2f}  accuracy of 'always no' {1 - y.mean():.1%}")

y, s = population(50_000, 0.01)                          # guardrail: a subgroup hidden by the average
group = rng.random(50_000) < 0.1
s[group & (y == 1)] -= 2                                 # the model is blind on this 10%
print("recall overall %.2f, on the small group %.2f" % (at_threshold(y, s, 1.0)[1], at_threshold(y[group], s[group], 1.0)[1]))
```

Run it: `python learn.py run 10`. On a laptop CPU it prints (times will differ):

```text
positives  50%: ROC AUC 0.920  AP 0.921  precision 0.84  recall 0.84  accuracy of 'always no' 49.9%
positives   1%: ROC AUC 0.920  AP 0.281  precision 0.05  recall 0.84  accuracy of 'always no' 99.0%
recall overall 0.76, on the small group 0.21
```

## In production

Write the metric's card before you begin: which decision it guides, what value makes the model useful, how the current process performs without a model. Always report an uncertainty interval and the size of each subgroup. In production prevalence shifts: recompute precision on recent data rather than trusting the notebook's.

## Where it breaks

- **Macro and micro averages confused.** With unbalanced classes they tell different stories: state which you use.
- **Comparing models at threshold 0.5.** One may simply be less calibrated. Compare curves or fix recall.
- **Imperfect labels.** If annotators agree 92% of the time, a model at 97% is learning their quirks.

## Exercise: Metrics with an error bar

"Find me 90% precision" is how requirements are really phrased. Return the recall you get at that precision and the threshold to deploy, handle tied scores properly, then attach a bootstrap interval to any metric.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 10
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

For three products you know (spam filter, diagnosis, recommendations) choose a main metric and a guardrail. **Done when** for each you can describe a model that improves the metric while hurting the product, and how you would notice.

## Check your understanding

**1. Fraud at 0.1%. A model has 99.9% accuracy. Is it good?**

- **A.** Yes, excellent
- **B.** Cannot say: always answering 'no' gives the same number
- **C.** Yes, if the test set is large

<details>
<summary>Answer</summary>

**B.** Accuracy must always be compared with the trivial answer.

</details>

**2. The team can review 100 cases a day. Which metric matters?**

- **A.** Precision in the top 100
- **B.** ROC AUC
- **C.** Accuracy

<details>
<summary>Answer</summary>

**A.** Only those 100 become work: what matters is how many are real.

</details>

## Go deeper

- [scikit-learn: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [The Precision-Recall Plot Is More Informative than the ROC Plot](https://doi.org/10.1371/journal.pone.0118432)

---

[← 9. Splitting data and stopping leakage](../09-data-splits-leakage/README.md) &nbsp;·&nbsp; [11. Rare classes and honest probabilities →](../11-calibration-imbalance/README.md)
