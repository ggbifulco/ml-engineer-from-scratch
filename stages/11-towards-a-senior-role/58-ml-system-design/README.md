[ML Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Designing an ML system from start to finish

"We want to stop fraud with AI." Where do you start? A method in eight steps, with the sums to do at each one, applied to two complete cases. It is also the question they ask in interviews.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/58-ml-system-design/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/ml-system-design)

## Why you need it

First day in a small bank. The director tells you: "We want to stop fraud with artificial intelligence. How long will it take?"

The temptation is to open a notebook and try a model. But you still know almost nothing: what happens to a suspicious payment? Who checks it? What does it cost to disturb an honest customer? How quickly must you answer? An excellent model that answers in two seconds, when the card waits for one, is no use to anybody.

**System design** is the art of answering these questions before writing code. You already have all the pieces: data, models, evaluation, serving, monitoring. Here you learn to put them together and, above all, to **leave out those that are not needed**.

It is also a classic test in interviews for ML Engineers: "Design the recommender system of a video app", forty-five minutes and a whiteboard. There is no right answer. They look at how you reason.

In this lesson you follow a method in eight steps, do the sums with small calculators in Python and apply it to two very different systems: a bank's fraud detection and the home page of a video app.

## How it works

### Eight steps, always the same

![The method in eight steps](figures/method.en.svg)

*The first four do not need a model. They are also the ones most often skipped.*

**1. Goal.** Which decision changes, and who makes it? "Stop fraud" becomes: "for every payment choose between letting it through and sending it to a human check". Also write how success is measured in euros or in time, not in AUC.

**2. Numbers.** How many requests per second, how quickly, how much data. Orders of magnitude are enough.

**3. Data.** What do we know *at the moment* of the decision? Where do the labels come from, and how late?

**4. Baseline.** The simplest solution that might work, preferably without a model.

**5. Model.** The simplest one that beats the baseline by enough to be worth it.

**6. Serving.** Batch or real time? What happens if the service does not answer?

**7. Evaluation.** First offline, with a split by date, then an A/B test or a shadow trial.

**8. Monitoring.** What you check every day, who is alerted, when to retrain.

### Doing sums in your head

There are 86,400 seconds in a day, so about a hundred thousand. It is the only number to remember:

$$
\text{requests per second} = \frac{\text{users} \times \text{requests per day}}{86{,}400} \times \text{peak}
$$

The **peak** accounts for the fact that nobody spreads their visits evenly: a factor between 3 and 10 is a reasonable estimate. With a million requests a day and a peak of 5, there are about 60 per second. Even a modest machine can cope.

### A threshold is chosen in euros

Every flagged payment has a cost (the person who checks) and sometimes does damage (the honest customer who gets angry and changes bank). Every fraud found saves its amount.

$$
\text{gain} = \text{frauds avoided} - \text{checks} \times c - \text{honest customers stopped} \times p \times V
$$

$c$ is the cost of a check, $p$ the probability that an honest customer leaves, $V$ how much that customer is worth. For each threshold you can compute the gain and choose the highest point.

### The time available

The bank's app allows 100 milliseconds. In that time you must read the customer's profile, the history, the device, and then query the model.

![Where the milliseconds go](figures/budget.en.svg)

*Reads that do not depend on one another are done together.*

It is called a **latency budget**: you divide the total time among the pieces, as you do with money. And reason about the **99th percentile**, that is the time only one request in a hundred exceeds. An average of 60 ms hides the people who wait for 400.

### Night or real time?

The right question is not "which is more modern" but "does the decision depend on what happened in the last few minutes?". If not, compute everything at night and save the results in a table. A nightly job that breaks you repair in the morning; a real-time service that breaks wakes somebody up.

There is a middle way: computing on request and keeping the result for an hour in a **cache**, a fast memory of the answers already given.

### The first case, drawn

![The fraud system](figures/fraud.en.svg)

*The loop at the bottom matters as much as the one at the top: today's decisions become tomorrow's data.*

Read it from the left. The payment arrives at the API and, in parallel, at Kafka, which updates the counts in the feature store. The API reads the features and asks for the score. If it is above the threshold, the payment goes to a person. Their verdict becomes a label, and every week the model is retrained.

## Build it

### Step 1: orders of magnitude

Two systems, three numbers each. `peak` is 5, `bytes_each` the space taken by each recorded request.

```python
import math
import numpy as np

def estimate(users, per_day, bytes_each, peak=5, keep_days=365):
    """Orders of magnitude: is it a problem of one machine or of a hundred?"""
    day = users * per_day
    return {"per second": day / 86_400, "at the peak": day / 86_400 * peak,
            "TB per year": day * bytes_each * keep_days / 1e12}

for name, args in {"payments of a small bank": (400_000, 1.5, 500),
                   "home page of a video app": (20_000_000, 8, 4_000)}.items():
    print(name, {k: round(v, 1) for k, v in estimate(*args).items()})
```
```text
payments of a small bank {'per second': 6.9, 'at the peak': 34.7, 'TB per year': 0.1}
home page of a video app {'per second': 1851.9, 'at the peak': 9259.3, 'TB per year': 233.6}
```

The bank receives 7 payments per second, 35 at the worst moment: two small machines are enough, and the second is there only in case the first breaks. In a year the data take up 0.1 TB and fit in an ordinary Postgres.

The video app gets to 9,000 requests per second and 234 TB a year. Here you do need Spark, a queue, many machines. Same method, opposite answers. Anyone who proposes the same design for both has not done the sums.

### Step 2: the bank's threshold

We simulate 200,000 payments, two frauds in a thousand, and a fair model. A check costs 4 euros; an honest customer who is stopped leaves in 2% of cases, and is worth 300.

```python
rng = np.random.default_rng(0)
n = 200_000
fraud = rng.random(n) < .002                                # 2 in a thousand
amount = rng.gamma(2, 45, n) * np.where(fraud, 3, 1)
score = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + 3.2 * fraud - 4)))

def yearly(threshold, call=4, annoyed=.02, customer=300):
    """Money compared with doing nothing, for these 200,000 payments."""
    stop = score > threshold
    saved = amount[stop & fraud].sum()
    calls = stop.sum() * call                               # someone checks each one
    lost = (stop & ~fraud).sum() * annoyed * customer       # good customers who leave
    return saved - calls - lost, stop.sum(), (stop & fraud).sum() / fraud.sum()

for t in (.02, .05, .1, .2, .4):
    money, checks, recall = yearly(t)
    print(f"threshold {t:4}: checks {checks:6,}   frauds found {recall:4.0%}   {money:9,.0f} euros")
```
```text
threshold 0.02: checks 91,751   frauds found 100%    -800,940 euros
threshold 0.05: checks 29,445   frauds found  98%    -179,639 euros
threshold  0.1: checks  7,351   frauds found  91%      34,584 euros
threshold  0.2: checks  1,152   frauds found  70%      72,602 euros
threshold  0.4: checks    169   frauds found  35%      38,821 euros
```

![The gain as the threshold changes](figures/money.en.svg)

*On the left too many honest customers are disturbed, on the right too many frauds get through.*

With the threshold at 0.02 you find all the frauds and **lose 800,000 euros**: 91,751 checks to stop a few hundred thieves. At 0.2 you find 70% of them and gain 72,602 euros. The highest recall is hardly ever the best choice, and without the costs you would have no way of telling.

### Step 3: 600 checks and no more

In reality the office has a fixed number of people. Then you do not need a threshold, you need an **order**.

```python
print("frauds in all:", fraud.sum())
capacity = 600                                              # checks the office can really do
by_rule = np.argsort(-amount)[:capacity]                    # no machine learning at all
by_model = np.argsort(-score)[:capacity]
by_value = np.argsort(-score * amount)[:capacity]           # expected loss: chance x amount
for name, chosen in (("largest amounts", by_rule), ("model score", by_model),
                     ("score x amount", by_value)):
    print(f"{name:16} frauds {fraud[chosen].sum():3}   money saved "
          f"{amount[chosen][fraud[chosen]].sum():8,.0f} euros")
```
```text
frauds in all: 408
largest amounts  frauds 110   money saved   60,348 euros
model score      frauds 240   money saved   68,793 euros
score x amount   frauds 287   money saved   97,857 euros
```

![Money saved with 600 checks](figures/queue.en.svg)

*Same people, same hours of work.*

The baseline without a model, checking the largest amounts, already saves 60,348 euros. That is precious information: it can go online tomorrow. The model's score gets to 68,793, only 14% more. Multiplying it by the amount takes it to 97,857.

The biggest jump does not come from a better model, but from **a multiplication** that takes the goal into account.

### Step 4: within 100 milliseconds

Each piece has a typical time and a tail of slow cases. We simulate a hundred thousand requests.

```python
def response(parts, size=100_000, seed=0):
    """Each step has a typical time and a tail. Steps in the same list run together."""
    r = np.random.default_rng(seed)
    total = np.zeros(size)
    for together in parts:
        total += np.max([r.lognormal(math.log(ms), .5, size) for ms in together], axis=0)
    return np.percentile(total, [50, 99]).round()

print("one after another: ", response([[20], [30], [25], [40]]), "ms (median, 99th percentile)")
print("reads in parallel: ", response([[20, 30, 25], [40]]), "ms")
print("with a lighter model:", response([[20, 30, 25], [12]]), "ms")
```
```text
one after another:  [125. 237.] ms (median, 99th percentile)
reads in parallel:  [ 82. 182.] ms
with a lighter model: [ 52. 118.] ms
```

In a row, the median time is 125 ms: over budget already in one case out of two. With the reads in parallel it drops to 82, but the 99th percentile is still 182. With a lighter model you get to 52 and 118.

A few requests in a hundred are still out. The solution is not to chase them one by one, but to **decide beforehand what to do**: after 100 ms the simple rule applies, "block if above 500 euros", and you move on. This is called a **fallback**.

### Step 5: two million videos

Second case. The accurate model takes half a millisecond per video, the two towers' dot product one twenty-five-thousandth of that time. `quick` is the opinion of the light model, `true` that of the heavy one, which is similar but not the same.

```python
items, budget_ms = 2_000_000, 100
heavy, light = .5, .00002                                   # ms per item: big model, dot product
print(f"big model on everything: {items * heavy / 1000:,.0f} seconds")
quick = rng.normal(size=items)                              # the opinion of the light model
true = quick + rng.normal(0, .5, items)                     # what the big one would say
best = np.argpartition(-true, 50)[:50]                      # the 50 films we would like to show
for keep in (100, 500, 2000):
    ms = items * light + keep * heavy / 16                  # 16 at a time on the machine
    passed = quick >= np.partition(quick, -keep)[-keep]     # the first cut
    print(f"keep {keep:5}: {ms:5.0f} ms {'ok ' if ms <= budget_ms else 'too slow'}"
          f"  best 50 still in the race {passed[best].mean():.0%}")
```
```text
big model on everything: 1,000 seconds
keep   100:    43 ms ok   best 50 still in the race 48%
keep   500:    56 ms ok   best 50 still in the race 70%
keep  2000:   102 ms too slow  best 50 still in the race 90%
```

![How many candidates to pass on](figures/funnel.en.svg)

*A trade-off between time and good videos lost along the way.*

The accurate model on everything would take 1,000 seconds per person. With the funnel from the lesson on recommendations you stay within a few milliseconds, but lose something: with 100 candidates only 48% of the best videos get through, with 500 it is 70%. With 2,000 you get to 90% and go slightly over budget.

This is where a concrete discussion starts: 1,500 candidates? A model 10% faster? A more accurate first stage? These are choices to make with this table in front of you.

### Step 6: the night, the request, the cache

A million users. How many predictions are needed?

```python
popularity = 1 / np.arange(1, 1_000_001) ** 0.9             # who asks: a few people very often
popularity /= popularity.sum()
for days_active, name in ((.05, "5% of the users come back each day"), (.6, "60% come back")):
    users = 1_000_000
    batch = users                                           # one prediction per user, every night
    online = users * days_active * 3                        # three visits each
    print(f"{name}: nightly {batch:,} predictions, on request {online:,.0f}")
hits = {k: popularity[:k].sum() for k in (1_000, 50_000)}
print("a cache with the most requested:", {k: f"{v:.0%}" for k, v in hits.items()})
```
```text
5% of the users come back each day: nightly 1,000,000 predictions, on request 150,000
60% come back: nightly 1,000,000 predictions, on request 1,800,000
a cache with the most requested: {1000: '35%', 50000: '66%'}
```

If 5% of the users come back each day, the nightly job prepares a million lists and nobody looks at 950,000 of them. It is better to compute on request. If 60% come back, with three visits each, the night costs less.

The cache works because requests are concentrated: the thousand most requested items, 0.1% of the total, make up 35% of the traffic. With 50,000 you cover 66%.

### Step 7: choosing with your colleagues

Three solutions, four criteria, marks from 1 to 5 given by the group. The weights change with the company.

```python
options = {                                                 # marks from 1 to 5, given by the team
    "rules only":            {"value": 2, "time": 5, "cost": 5, "risk": 4},
    "batch model, nightly":  {"value": 3, "time": 4, "cost": 4, "risk": 4},
    "real-time model":       {"value": 5, "time": 2, "cost": 2, "risk": 3}}
for name, weights in {"startup, 3 people": {"value": 2, "time": 4, "cost": 3, "risk": 1},
                      "bank with a team": {"value": 5, "time": 1, "cost": 1, "risk": 3}}.items():
    marks = {o: sum(v[k] * w for k, w in weights.items()) / sum(weights.values())
             for o, v in options.items()}
    print(name, "->", max(marks, key=marks.get), {k: round(v, 1) for k, v in marks.items()})
```
```text
startup, 3 people -> rules only {'rules only': 4.3, 'batch model, nightly': 3.8, 'real-time model': 2.7}
bank with a team -> real-time model {'rules only': 3.2, 'batch model, nightly': 3.5, 'real-time model': 3.8}
```

For a startup of three people rules win, for a bank with a team the real-time model does. The solutions are the same, the priorities change.

The numbers do not decide for you, and with slightly different weights the result may flip. They serve to bring disagreements into the open: if somebody gives risk a 5 and somebody else a 1, that is what you need to talk about.

Run it: `python learn.py run 58`.

## In production

### The design document

Before writing code, write two pages and have them read. This outline almost always works:

```markdown
# Fraud check on card payments

Goal        Reduce fraud losses (today: about X euros a month). Not a goal: replacing the office.
Decision    For each payment: let it through, or send it to a person (600 checks available).
Success     Money saved, minus checks. Honest customers stopped: no more than 0.5%.
Numbers     35 payments/s at the peak. Answer within 100 ms (99th percentile).
Data        Payments (Postgres), counts of the last 10 minutes (streaming). Labels: 30-60 days late.
Baseline    The largest amounts first. Online by week 2.
Model       Gradient boosting. Order by score x amount.
If it fails After 100 ms: the simple rule. The payment never waits.
Evaluation  Split by date. Then 4 weeks in shadow, then 10% of the payments.
Monitoring  Share flagged per hour, age of the features, precision when the labels arrive.
Risks       Customers of some areas stopped more often: measure it. The thieves adapt.
Open points Who answers on Sunday?
```

The **"Not a goal"** line avoids half of the future arguments. "Open points" honestly says what you do not know yet.

### Late labels

A customer notices a fraud after weeks. If today you train on yesterday's payments, the frauds not yet reported appear as good payments, and the model learns that they are fine. You have two options: leave out the last 60 days, or keep them knowing that the labels are incomplete.

There is a subtler problem. Of the payments you **block** you will never know for certain whether they were frauds. A small random share let through, on low amounts, is a costly but honest way of continuing to learn. It is the exploration of the lesson on recommendations.

### In what order to build

| Week | What is online |
|---|---|
| 1-2 | The simple rule, with a log of every decision |
| 3-5 | The first model in shadow: the rule still decides |
| 6-7 | The model decides on 10% of the payments |
| 8 | All the traffic, with the rule ready as a fallback |
| Later | Real-time features, if the measurements say they are worth the expense |

The times are an example. What matters is that **every phase leaves something that works**, and that the riskiest part, the connection with the bank's systems, is tackled straight away and not at the end.

### The interview

Forty-five minutes go quickly. A division that works:

1. **Five minutes of questions.** Who uses the system? Which decision? How many users? Is there something already? Almost everybody is in a hurry and skips them.
2. **Five minutes of numbers**, out loud.
3. **Ten minutes on the complete design**, even a rough one, from end to end.
4. **Fifteen minutes on two points** chosen by you or by the interviewer: the features, the retrieval, the labels.
5. **Ten minutes on what may go wrong**: evaluation, drift, fallback, fairness.

The sentences that make the difference are those with a trade-off inside: "I would start with batch because the decision is daily; if we found out that freshness matters, I would move to real time, and the price would be a service to watch over". If you do not know something, say so and explain how you would find out.

## Where it breaks

**Starting from the model.** "I would use a transformer", said in the first minute. Without the decision, the numbers and the data nobody can say whether it is a good idea, not even you.

**Building for imaginary traffic.** Kafka, Kubernetes and a feature store for 7 requests per second. Every extra piece has to be updated, paid for and repaired at night.

**Using a piece of data that does not exist yet.** The fraud office's verdict is a perfect feature, and it arrives two days later. For every feature ask yourself: at what time do I know it?

**Forgetting what happens when it breaks.** The service will go down. If nobody has decided what to do, an error message will decide.

**Promising an accuracy.** "We will get to 95%" before having seen the data. Promise instead a date for the baseline and one for the first measurement.

**No owner.** The project goes online, its author changes job, and six months later nobody knows how to retrain. The name of who looks after it is part of the design.

## Key terms

| Term | What it means |
|---|---|
| System design | Deciding how the pieces of a system fit together, before building them |
| Order of magnitude | An estimate in powers of ten: 10, 100, 1,000 |
| Peak | How far the worst moment exceeds the average |
| Expected value | Probability times consequence: what a choice is worth on average |
| Latency budget | The total time divided among the pieces of the system |
| 99th percentile | The time only one request in a hundred exceeds |
| Fallback | What you do when the main piece does not answer |
| Cache | A fast memory of answers already computed |
| Shadow | The new model works on real traffic, without deciding |
| Late label | A right answer that is known only after days or months |
| Design document | Two pages with goal, numbers, choices and risks |
| Trade-off | A choice in which improving one thing makes another worse |

## Exercise: Three sums for a real design

The calculations that make the difference between a drawing on a whiteboard and a system that holds up.

- **`machines`** estimates how many machines are needed at the worst moment, plus the spare ones. *Hint: round up, and only at the end.*
- **`best_threshold`** finds the threshold that earns the most, trying all the scores present in the data. *Hint: sort from the highest score and use `np.cumsum`: each position gives you the gain of stopping everything up to there. Watch out for equal scores: they are all stopped together or not at all.*
- **`decide`** always answers within the given time. The reads start together; if one is slow or breaks, the simple rule decides. *Hint: `asyncio.TaskGroup` starts the reads and, if one fails, stops the others. `asyncio.wait_for` sets the time limit on all the work, model included.*

The tests also check that no read is left pending after the answer.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 58
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** An app has 3 million users a day, 4 requests each and a peak of 6. How many requests per second? If a machine can handle 200, how many machines do you need, counting one in reserve? *Hint: use a hundred thousand seconds a day and then compare with the exact sum.*
2. **Shift the costs.** In step 2 take the cost of a check to 20 euros and then to 50 cents. Where does the best threshold move, and why? *Hint: `yearly` already has the parameter `call`.*
3. **The document.** Write the two pages for one of these: predicting which dishes a restaurant will run out of, sorting a town hall's emails, warning about who is about to leave a gym. *Hint: start from the "Decision" line. If you cannot write it, the project is not ready.*
4. **Forty-five minutes.** With a friend and a stopwatch design the search of an online shop, following the division above. Then swap roles. *Hint: the interviewer should often ask "what if the data arrived late?".*

**Done when** your document contains a decision, at least four numbers, a baseline that can go online in two weeks and a line that says what happens when the model does not answer.

## Check your understanding

**1. "We want a model for fraud." What is the first question to ask?**

- **A.** Which algorithm do you prefer?
- **B.** How many GPUs do you have?
- **C.** What happens when the model flags a payment?

<details>
<summary>Answer</summary>

**C.** A model is there to make a decision. If you do not know which one, you can choose neither the metric nor the threshold.

</details>

**2. The office can check 600 payments. In what order do you put them?**

- **A.** By amount
- **B.** By probability of fraud
- **C.** By probability × amount

<details>
<summary>Answer</summary>

**C.** It is the expected loss. In the lesson it saves 97,857 euros against 68,793 with the score alone.

</details>

**3. Three reads of 20, 30 and 25 ms, then the model at 40 ms. How much do you save by doing the reads in parallel?**

- **A.** Nothing
- **B.** 45 ms
- **C.** 75 ms

<details>
<summary>Answer</summary>

**B.** In a row they are 75 ms, together you wait only for the slowest, 30. The model stays out of the sum.

</details>

**4. When does it pay to compute predictions every night instead of on request?**

- **A.** When the decision does not depend on what happened in the last few minutes
- **B.** When the model is a neural network
- **C.** Never, real time is always better

<details>
<summary>Answer</summary>

**A.** Batch is simpler, costs less and can be repaired calmly. Real time is for when freshness changes the decision.

</details>

**5. Why start from a baseline without machine learning?**

- **A.** Because models are forbidden in banks
- **B.** Because it goes online straight away and tells what the model is really worth
- **C.** Because it is always more accurate

<details>
<summary>Answer</summary>

**B.** A simple rule builds data, tools and trust. And if the model beats it only slightly, perhaps it is not needed.

</details>

## Go deeper

- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)
- [Google Cloud: MLOps, continuous delivery and automation pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)

---

[← 57. Reliability: measurable promises, load and incidents](../57-reliability-slo/README.md) &nbsp;·&nbsp; [59. Leading a technical project: deciding, writing, helping others grow →](../59-technical-leadership/README.md)
