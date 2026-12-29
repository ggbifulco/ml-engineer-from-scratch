[ML Engineer from scratch](../../../README.md) / [From model to production](../README.md)

# Training-serving skew: when the model sees different data

In the notebook the model is great, in production it gets things wrong. The model is the same: the numbers it receives have changed. You learn where the differences come from and how to find them in a day.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/42-training-serving-skew/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/training-serving-skew)

## Why you need it

A fraud model blocks 82% of the frauds, in the tests. You put it into production. After a week it has blocked **zero**. No error, no message, the service answers in a few milliseconds.

The model is the same file. What changed? The numbers it receives. In training someone divided the amount of the payment by the customer's usual spend. In the app, another person wrote the same division, but the usual spend was stored in **cents**.

It is called **training-serving skew**: the same information computed in two different ways, one during training and one during use (*serving*). It is among the most common failures of machine learning in production, and among the hardest to see, because each piece on its own works.

In this lesson you will see the four main causes, one at a time:

- a formula rewritten with a small difference;
- a value taken from the future;
- information that had not arrived yet at that moment;
- data a few hours old.

Then you will build the check that finds them all.

## How it works

### Two roads for the same number

![Two roads to compute the same feature](figures/roads.en.svg)

*If the two numbers differ, the model reasons about a customer who does not exist.*

Why are there two roads? Because the needs differ. Training works on millions of rows together, at night, with a query on an archive. The app works on one customer at a time, in a few milliseconds, often in another language. Two teams, two programs, a single definition, kept in someone's head.

Let us call $x_{\text{train}}$ and $x_{\text{serve}}$ the values computed on the two roads for the same customer at the same moment. What we want is called **parity**:

$$
\left| x_{\text{train}} - x_{\text{serve}} \right| \le \varepsilon
$$

$\varepsilon$ (epsilon) is a tiny tolerance, for the computer's rounding.

### Why the metrics do not notice

Our model uses the logarithm of the ratio between amount and usual spend. If the denominator is 100 times larger,

$$
\ln \frac{a}{100 \, m} = \ln \frac{a}{m} - \ln 100 \approx \ln \frac{a}{m} - 4.6
$$

where $a$ is the amount and $m$ the usual spend. All the values drop by the **same** quantity. The order among customers does not change, so the AUC, which looks only at the order, stays identical. But the threshold for blocking is a fixed number, and now nobody reaches it.

![The values moved away from the threshold](figures/moved.en.svg)

*The shape is the same, the position is not.*

### The right value, at the right moment

Ada's credit limit was 1,000 euros in January, 2,000 from February, 9,000 from mid-March. To teach the model what happened with a payment on 1 March you need the limit **of that day**.

![The limit must be read on the day of the payment](figures/pointintime.en.svg)

*The customer table says 9,000. On 1 March, though, the value was 2,000.*

Most company tables keep only the latest value. If you join March's payments with today's table, you give the model information from the future. The correct join is called a **point-in-time join**: for each event, the latest value known **before** that moment.

### Happened does not mean known

There is a subtler trap. A transfer made on 3 March can appear in our archives on the 5th. On 4 March the app did not know about it.

![When it happened and when we got to know](figures/known.en.svg)

*Counting transfers by the date they happened, training uses information the app could not have.*

So you need **two dates** for each row: when it happened and when we recorded it. Training must use the second.

### Data that age

Some features are computed once a day. At 11 pm the app uses a value from 23 hours earlier.

![A value computed at midnight](figures/nightly.en.svg)

*The yellow line is a photo taken at midnight, the blue one is reality.*

It is not a mistake, it is a choice about cost. The mistake is training the model on the blue line and then giving it the yellow one: it learnt to trust perfectly fresh data, and will trust old data just as much.

### Skew or drift?

| | Skew | Drift |
|---|---|---|
| What changes | The way of computing | The world |
| When | From day one | As time goes by |
| How you find it | Comparing the two calculations on the same customer | Comparing today's customers with yesterday's |
| Remedy | Fix the code | Retrain |

Retraining a model that suffers from skew is useless: the training data are already right. You will see drift in the lesson on monitoring.

## Build it

### Step 1: euros and cents

We create 8,000 payments. In a fraud the amount is usually three times the customer's usual spend. The same feature is computed in two ways.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

n = 8000
usual = rng.lognormal(3.5, 0.8, n)                         # what each customer normally spends
fraud = (rng.random(n) < 0.1).astype(int)
amount = usual * rng.lognormal(0, 0.4, n) * np.where(fraud, 3, 1)

def in_training(amount, usual): return np.log(amount / usual)
def in_the_app(amount, usual): return np.log(amount / (usual * 100))   # someone stored cents

half = n // 2
model = LogisticRegression().fit(in_training(amount, usual)[:half, None], fraud[:half])
for name, feature in {"as in training": in_training, "as in the app": in_the_app}.items():
    p = model.predict_proba(feature(amount, usual)[half:, None])[:, 1]
    print(f"{name}: AUC {roc_auc_score(fraud[half:], p):.3f}, "
          f"frauds blocked {(p[fraud[half:] == 1] > 0.3).mean():.0%}")
```
```text
as in training: AUC 0.976, frauds blocked 82%
as in the app: AUC 0.976, frauds blocked 0%
```

Identical AUC, 0.976, and frauds blocked from 82% to **zero**. If monitoring looked only at the AUC, everything would be green.

`[:half, None]` takes the first half of the values and puts them in a column, as scikit-learn wants. `0.3` is the threshold above which the payment is blocked.

### Step 2: the limit of that day

`history` keeps each change with its date. `pd.merge_asof` does the point-in-time join: for each event it looks for the latest earlier row of the same user.

```python
history = pd.DataFrame({                                   # how the credit limit changed
    "user": ["Ada", "Ada", "Ada", "Leo"],
    "limit": [1000, 2000, 9000, 500],
    "known_at": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-15", "2026-01-10"])})
events = pd.DataFrame({
    "user": ["Ada", "Ada", "Leo", "Leo"],
    "at": pd.to_datetime(["2026-01-20", "2026-03-01", "2026-01-05", "2026-03-01"])})

today = history.groupby("user")["limit"].last()
right = pd.merge_asof(events.sort_values("at"), history.sort_values("known_at"),
                      left_on="at", right_on="known_at", by="user")
right["today's value"] = right["user"].map(today)
print(right[["user", "at", "limit", "today's value"]].to_string(index=False))
```
```text
user         at  limit  today's value
 Leo 2026-01-05    NaN            500
 Ada 2026-01-20 1000.0           9000
 Ada 2026-03-01 2000.0           9000
 Leo 2026-03-01  500.0            500
```

Compare the last two columns. For Ada, in January, the right value is 1,000 and today's table says 9,000. On 5 January Leo did not have a limit yet: `NaN`, and so it must stay. Filling it with 500 would be making things up.

Two practical details: `merge_asof` wants the tables sorted by date, and a value recorded **at the same instant** as the event is accepted. If the limit is updated precisely because of the event, use `allow_exact_matches=False`.

### Step 3: the two dates

Three transfers, each with the day it happened and the one it entered our archives.

```python
transfers = pd.DataFrame({
    "happened": pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04"]),
    "loaded": pd.to_datetime(["2026-03-02", "2026-03-05", "2026-03-06"]),   # when we got to know
    "euros": [100, 700, 50]})
now = pd.Timestamp("2026-03-04 12:00")
print("by date of the event:", transfers.loc[transfers["happened"] <= now, "euros"].sum())
print("by what we knew:     ", transfers.loc[transfers["loaded"] <= now, "euros"].sum())
```
```text
by date of the event: 850
by what we knew:      100
```

850 euros against 100. On 4 March at noon the app saw only the first transfer. A model trained with 850 learns from an app that does not exist.

### Step 4: fresh at home, old on the road

2,000 days of a shop, hour by hour. The feature says how busy it is, the goal is to predict whether a product sells out. Three situations: all fresh (the notebook), fresh training and use with the midnight value (the mistake), the midnight value in both (the honest way).

```python
hours = 24 * 2000                                          # 2,000 days of a shop, hour by hour
level = np.zeros(hours)                                    # how busy it is, compared with usual
for h in range(1, hours):
    level[h] = 0.95 * level[h - 1] + rng.normal(0, 0.31)   # it changes within a day
sold_out = (rng.random(hours) < 1 / (1 + np.exp(-2 * level))).astype(int)
fresh = level                                              # what the notebook sees
nightly = level[(np.arange(hours) // 24) * 24]             # what the app sees: frozen at midnight

cut = 24 * 1200
def result(train_on, use):
    m = LogisticRegression().fit(train_on[:cut, None], sold_out[:cut])
    p, truth = m.predict_proba(use[cut:, None])[:, 1], sold_out[cut:]
    sure = p > np.quantile(p, 0.8)                         # the fifth with the highest risk
    return roc_auc_score(truth, p), p[sure].mean(), truth[sure].mean()

print("training  use       AUC    it says  it happens")
for train_name, train_on, use_name, use in (("fresh", fresh, "fresh", fresh),
                                            ("fresh", fresh, "nightly", nightly),
                                            ("nightly", nightly, "nightly", nightly)):
    auc, says, happens = result(train_on, use)
    print(f"{train_name:8s}  {use_name:8s}  {auc:.2f}  {says:7.0%}  {happens:10.0%}")
```
```text
training  use       AUC    it says  it happens
fresh     fresh     0.86      92%         93%
fresh     nightly   0.72      93%         79%
nightly   nightly   0.72      76%         79%
```

"It says" is the average probability the model declares in the fifth of cases with the highest risk, "it happens" is what really happens.

- In the notebook AUC 0.86 and correct predictions: 92% declared, 93% real.
- In the app with the old value the AUC drops to 0.72 and the model **exaggerates**: it says 93%, 79% happens.
- Trained on the old value, the AUC stays at 0.72, because that is all the information there is. But now it says 76% and 79% happens: it learnt to be prudent.

Honesty has two advantages: reliable probabilities, and a true number to report **before** the release. If 0.72 is not enough, you now know it is worth paying for fresher data.

### Step 5: a single definition

The most effective cure is a single function, used by the night query and by the app.

```python
def spend_ratio(amount, average):                          # one definition, used by everybody
    """Payment divided by the customer's usual spend. No history: 1, a neutral value."""
    if average is None or not average > 0:                 # None, 0 and NaN all end here
        return 1.0
    return round(amount / average, 4)

table = pd.DataFrame({"amount": [200, 30, 50], "average": [20, 60, np.nan]})
table["ratio"] = [spend_ratio(a, m) for a, m in zip(table["amount"], table["average"])]
print(table)                                               # the night job, on the whole table
print("the app, one customer:", spend_ratio(200, 20), spend_ratio(50, None))
```
```text
   amount  average  ratio
0     200     20.0   10.0
1      30     60.0    0.5
2      50      NaN    1.0
the app, one customer: 10.0 1.0
```

The case of customers without a history is decided **once**, inside the function, with a line of explanation. That is where most differences are born: not in the formula, but in the odd cases.

`not average > 0` looks convoluted, but it is on purpose: with `NaN` any comparison is false, so this form catches zero, negatives and missing values together.

### Step 6: comparing the two worlds

Sometimes the second copy already exists, written by others. `rewritten` has two differences: it returns 0 instead of 1 when there is no history, and in France it cuts off the decimals. To find out, the app **logs** the value it used, and we compute it again.

```python
def rewritten(amount, average, country):                   # what another team wrote in the app
    if not average: return 0.0                             # 1. another value for new customers
    ratio = amount / average
    return float(int(ratio)) if country == "FR" else ratio # 2. a rounding, in one country

log = []                                                   # what the app really used
for i in range(3000):
    paid, country = float(rng.gamma(2, 40)), rng.choice(["IT", "FR", "DE"])
    average = None if rng.random() < 0.08 else float(rng.gamma(4, 20))
    log.append({"id": i, "amount": paid, "average": average, "country": country,
                "online": rewritten(paid, average, country)})
log = pd.DataFrame(log)
log["offline"] = [spend_ratio(a, None if pd.isna(m) else m)
                  for a, m in zip(log["amount"], log["average"])]
log["different"] = (log["online"] - log["offline"]).abs() > 1e-3
print(f"different: {log['different'].mean():.1%} of the requests")
```
```text
different: 37.7% of the requests
```

38% of the requests get a number different from the training one. We know there is a problem, not yet where.

### Step 7: finding the culprit

You split into groups, look at where the differences concentrate and read one example of each kind.

```python
log["history"] = np.where(log["average"].isna(), "new customer", "known")
print(log.groupby(["country", "history"])["different"].mean().unstack().map("{:.0%}".format))
example = log[log["different"]].groupby("history").first()
print(example[["country", "amount", "average", "online", "offline"]].round(2).to_string())
```
```text
history known new customer
country
DE         0%         100%
FR       100%         100%
IT         0%         100%
             country  amount  average  online  offline
history
known             FR   18.15    57.34     0.0     0.32
new customer      FR   46.14      NaN     0.0     1.00
```

![The differences by country and type of customer](figures/parity.en.svg)

*One row all red and one column all red: two separate mistakes.*

The table speaks for itself. All the new customers, in every country: a mistake in handling those without a history. All of France, even with known customers: a French-only mistake. The two examples confirm it: 0.0 instead of 1.0, and 0.0 instead of 0.32.

Without splitting by groups you would have looked for **one** cause for the 38%, and would not have found it.

Run it: `python learn.py run 42`.

## In production

### Three strategies

| Strategy | How it works | When |
|---|---|---|
| **Log and train** | The app saves the features it uses, and training reads those | The safest. But you must wait until you have enough data |
| **Shared code** | A single library, imported by both programs | Same language on the two roads |
| **Feature store** | A system that computes, keeps and distributes the features | Many models and many teams |

The first deserves attention: if training uses exactly what the app saw, skew **cannot** exist. Start logging from day one, even if you do not need it yet.

### What a feature store does

A **feature store** such as Feast keeps two copies of the same values: a historical archive for training, with the point-in-time join ready to use, and a fast database for the app. You write the definition once:

```python
names = ["payments:spend_ratio", "payments:count_24h"]

# training: for each event, the value known at that moment
training = store.get_historical_features(entity_df=events, features=names).to_df()

# the app: the latest value, in a few milliseconds
now = store.get_online_features(features=names, entity_rows=[{"customer": 42}]).to_dict()
```

It solves real problems, but it is one more system to manage. With one model and five features a shared function is enough.

### The daily check

Put it among the night jobs:

1. take 1,000 requests from the day before, with the features logged by the app;
2. compute the same features again with the training code, using the data **known at that moment**;
3. count the differences for each feature and for the main groups;
4. raise a warning if they exceed a threshold, for example 0.1%.

Before a release do the same with the shadow version of the previous lesson: it is the moment when fixing costs least.

### Who decides what "active" means

Many differences do not come from the code, but from words. "Active customer" for marketing means a visit in 90 days, for accounting a payment in 30. Keep a list of the features with definition, unit of measure, update frequency, behaviour when the value is missing and a person in charge. A one-page document saves weeks of searching.

## Where it breaks

**You compare averages instead of single rows.** The two averages can match while the values are swapped among customers. Parity is checked row by row.

**You compute again with today's data.** The check reports differences everywhere, because meanwhile the data changed. Use the date of the request, with the point-in-time join.

**Time zones.** Training uses UTC, the app uses local time. The feature "hour of the day" is off by an hour or two, and around midnight the day changes too. Save everything in UTC and convert only when needed.

**Categories written differently.** "IT", "it", "Italy". The model treats the last two as unknown. Normalise in the same place for everyone.

**A library updated on one side only.** A new version rounds or splits words differently. Same versions in training and in the service, pinned in a file.

**You fix the app without retraining.** If the mistake was in training, the model learnt wrong numbers. Fix, retrain and release the two things together.

## Key terms

| Term | What it means |
|---|---|
| Training-serving skew | The same feature with different values in training and in use |
| Serving | The moment when the model is really used |
| Parity | The two calculations give the same number for the same customer |
| Point-in-time join | Joining to each event the value known at that moment |
| Event date | When something happened |
| Recording date | When it entered our archives |
| Stale data | A value computed some time ago and not yet updated |
| Feature store | A system that computes features once and gives them to everyone |
| Drift | The world changing over time: it is a different problem |

## Exercise: Offline and online differences, with the cause

"2% of rows differ" tells nobody what to fix. Here the comparison also points to the most likely cause.

- **`difference`** compares two values of the same feature, one computed for training and one in production. It returns `None` if they agree, otherwise a word: `"missing"` if exactly one is missing, `"scale"` if one is the other multiplied or divided by 10, 100, 1000, 60 or 3600 (euros and cents, hours and seconds), `"rounding"` if they differ by less than 1%, `"value"` in all other cases. *Hint: check in this order and use `math.isclose` with `rel_tol=1e-6`. Remember that `NaN` does not even equal itself.*
- **`parity_report`** runs the comparison on all the rows and, for each feature, says how many it compared, how many differ, the most frequent cause and the code of the first wrong row, from which to start investigating. *Hint: skip the rows and features that exist on one side only.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 42
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A customer's balance: 100 from 1 January, 300 from the 10th, 50 from the 20th. Which value do you use for events on 9, 10 and 25 January? *Hint: 100, 300 (if the update came before the event) and 50.*
2. **A delay.** In step 2 add to `history` a column `loaded_at`, two days after `known_at`, and redo the join with that. Which rows change? *Hint: just change `right_on` and the sorting.*
3. **A third difference.** Add to `rewritten` a mistake that hits only amounts above 150 euros. With which split into groups do you find it? *Hint: `pd.cut(log["amount"], [0, 50, 150, 1000])`.*
4. **How fresh?** In step 4 compute the value every 6 hours instead of 24. How much does the AUC improve? *Hint: replace both 24s in the `nightly` line with 6.*

**Done when** you have a check that, given the log of an app, says for each feature how many rows differ, in which groups, with an example, and finds a mistake another person hid on purpose.

## Check your understanding

**1. What is training-serving skew?**

- **A.** The world changing over time
- **B.** A model too large for the server
- **C.** The same feature computed differently in training and in use

<details>
<summary>Answer</summary>

**C.** The world changing is called drift. Here the customer is the same, but two programs give them different numbers.

</details>

**2. You are preparing the training data for a payment made on 1 March. Which credit limit do you use?**

- **A.** The one known on 1 March
- **B.** Today's, which is more up to date
- **C.** The average of the year

<details>
<summary>Answer</summary>

**A.** Today's value contains the future: maybe the limit was raised precisely because that payment went well.

</details>

**3. The app will use a value computed every night. On which value do you train the model?**

- **A.** On the one updated to the second, more accurate
- **B.** On last night's, as the app will see it
- **C.** On both together

<details>
<summary>Answer</summary>

**B.** The model must learn how far to trust data a few hours old. If you train it on fresh data it will trust them too much.

</details>

**4. The AUC in production equals the one in the notebook. Can you rule out skew?**

- **A.** Yes, AUC measures everything
- **B.** Yes, if there are many customers
- **C.** No: if all the values move together the order does not change, but the threshold no longer works

<details>
<summary>Answer</summary>

**C.** In the lesson the AUC stays at 0.976 and the frauds blocked go from 82% to zero.

</details>

**5. What is the safest way to avoid differences?**

- **A.** Writing the formula twice, very carefully
- **B.** Having a single function used by training and app, and comparing a sample every day
- **C.** Retraining more often

<details>
<summary>Answer</summary>

**B.** Two copies sooner or later diverge. The daily comparison also catches what the shared function cannot prevent.

</details>

## Go deeper

- [Google: Rules of Machine Learning (rules 29-37)](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [Feast: Quickstart](https://docs.feast.dev/getting-started/quickstart)
- [pandas: merge_asof](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html)

---

[← 41. Model serving: making a model available to an app](../41-model-serving/README.md) &nbsp;·&nbsp; [43. Docker and CI/CD: releasing without breaking things →](../43-docker-cicd/README.md)
