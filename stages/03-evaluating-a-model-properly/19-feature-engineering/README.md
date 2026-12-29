[ML Engineer from scratch](../../../README.md) / [Evaluating a model properly](../README.md)

# Feature engineering: giving the model the right questions

"200 euros" says little, "ten times the usual spend" says almost everything. You learn to build features that really help: ratios, dates, categories, averages over time and missing values.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/19-feature-engineering/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/feature-engineering)

## Why you need it

Is a payment of 200 euros suspicious? You cannot answer, and neither can the model. For someone who usually spends 180 euros it is normal. For someone who usually spends 20 it is an alarm bell.

The column "amount" alone says little. The column "amount divided by usual spend" says almost everything. The starting data already contained both pieces of information, but nobody had asked the right question.

This work is called **feature engineering**: turning raw data into columns (the **features**) that make the answer easy to find. On tables it often matters more than the choice of model, and it is where what you know comes in, or what someone who has done that job for twenty years knows.

In this lesson you will build the transformations needed most often:

- ratios, differences and logarithms;
- dates and times, which go round in circles;
- categories, a few or thousands;
- averages over time, without looking at the future;
- missing values, which sometimes say more than the ones present.

## How it works

### Why the model does not get there on its own

A linear model can only weigh and add up the columns. It cannot divide one column by another. A tree model can ask questions like "amount > 100?", but to imitate a division it needs dozens of them. If you hand it the ratio, a single question is enough.

![Amount and usual spend of 700 payments](figures/ratio.en.svg)

*Looking only at the height (the amount), blue and orange mix. Looking at the distance from the line, they separate.*

The numeric transformations that pay off most:

| Transformation | Example | When you need it |
|---|---|---|
| Ratio | amount / usual spend | The comparison matters, not the value |
| Difference | price − last month's price | The change matters |
| Per unit | euros per square metre | Things of different sizes |
| Logarithm | $\ln(\text{amount})$ | A few huge values, many small ones |

The logarithm deserves an extra word. Between 10 and 20 euros there is the same *ratio* as between 1,000 and 2,000: double. With the logarithm the two distances become equal, 0.69. For money, inhabitants and website visits it is almost always the natural scale.

### Time goes round in circles

11 pm and midnight are one hour apart. But if you write the hour as a number, 23 and 0 look like opposite ends. The solution is to put the hours on a clock and use the two coordinates of each point:

$$
x = \sin\!\left(\frac{2\pi \cdot \text{hour}}{24}\right)
\qquad
y = \cos\!\left(\frac{2\pi \cdot \text{hour}}{24}\right)
$$

$2\pi$ is a full turn in radians, so $\text{hour}/24$ is the fraction of a turn. Sine and cosine are just the horizontal and vertical position of the point.

![Hours placed on a circle](figures/clock.en.svg)

*You need two columns: with the sine alone, 3 in the morning and 9 would have the same value.*

The same goes for days of the week (divide by 7) and months (by 12). From dates you can get much more: public holiday, days to the end of the month, days since the last purchase. With tree models the circle is less necessary, because they can cut the day into several pieces.

### Categories

"Rome", "Milan", "Turin" are not numbers. Writing 1, 2, 3 would be a mistake for a linear model: it would think Turin is worth three times Rome. With a few categories you use **one-hot encoding**: one column per city, with 1 in the right one and 0 in the others.

And with 2,000 shops? Two thousand almost empty columns. An alternative is **target encoding**: you replace each shop with the average of the answer in that shop, for example its percentage of frauds. A single column, very informative. And very dangerous.

### The trap of target encoding

Think of a shop with **one** sale, which was a fraud. Its average is 100%. When the model looks at that row it reads "100%", which is exactly the answer. It is leakage: you wrote the solution in the text of the exercise.

The defence is called **out of fold**. Split the training set into five parts and compute the code of each part using only the other four.

![How the out-of-fold code is computed](figures/fold.en.svg)

*No row contributes to its own code.*

The second defence is about shops with few data. One fraud in one sale does not mean 100% frauds. You mix the shop's average with the general one, as if each shop already had $m$ "normal" sales behind it:

$$
\text{code} = \frac{\text{sum of the shop} + m \cdot \text{general average}}{\text{number of sales} + m}
$$

$m$ is the strength of the brake. With a general average of 10% and $m = 20$, a shop with 1 fraud in 1 sale gets $(1 + 2)/21 \approx 0.14$. One with 200 in 200 gets 0.92.

![The code as sales grow](figures/shrink.en.svg)

*All the shops in the chart have only frauds. The more sales there are, the further the code moves away from the general average.*

### Averages over time: stopping just before

"How much does this customer usually spend?" is an average over the last 30 days. But last relative to when? Relative to the **moment of the decision**, and without counting the payment to decide on.

![The 30-day window before the payment](figures/window.en.svg)

*With the 200-euro payment inside, the average would be 80, and 200 would no longer look so strange.*

A feature built this way is called **point-in-time**: it only uses what was known at that moment. It is easy to understand and hard to respect, because tables usually contain *today's* situation.

### Missing values

An empty field always has a reason. The sensor was broken, the customer did not want to answer, the test was not prescribed because the patient was fine. Often that reason helps to predict.

So two moves: fill the hole with a neutral value, such as the **median** (the value in the middle when you sort them), and add a column that is 1 if the value was missing. Many tree models accept holes directly, and decide on their own which way to send them.

## Build it

### Step 1: the right question

Six thousand fake payments. Each customer has their own usual spend and whoever steals the card spends about four times as much. `quality` trains a logistic regression on the first half and measures the ROC AUC on the second: 0.5 is guessing at random, 1 is perfect.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

n = 6000
usual = rng.lognormal(3.5, 0.9, n)                         # what each customer normally spends
fraud = (rng.random(n) < 0.1).astype(int)
amount = usual * rng.lognormal(0, 0.4, n) * np.where(fraud, 4, 1)   # a thief spends 4 times as much
half = n // 2

def quality(*columns):                                     # learn on one half, test on the other
    X = np.column_stack(columns)
    X = (X - X[:half].mean(0)) / X[:half].std(0)
    model = LogisticRegression().fit(X[:half], fraud[:half])
    return roc_auc_score(fraud[half:], model.predict_proba(X[half:])[:, 1])

print(f"amount                    {quality(amount):.3f}")
print(f"amount and usual spend    {quality(amount, usual):.3f}")
print(f"amount / usual spend      {quality(amount / usual):.3f}")
print(f"logarithm of the ratio    {quality(np.log(amount / usual)):.3f}")
```
```text
amount                    0.844
amount and usual spend    0.983
amount / usual spend      0.994
logarithm of the ratio    0.994
```

With the amount alone 0.844. Giving the model the usual spend as well, 0.983. With a single column, the ratio, 0.994. Fewer columns, better result.

The logarithm of the ratio gives the same AUC: it does not change the order of the cases, and the ROC AUC only looks at the order. It does change the probabilities, though, which become more realistic.

### Step 2: times and dates

```python
hours = np.array([23, 0, 12])
angle = 2 * np.pi * hours / 24
circle = np.column_stack([np.sin(angle), np.cos(angle)])
print("as numbers:   23 to 0 =", abs(hours[0] - hours[1]), "  23 to 12 =", abs(hours[0] - hours[2]))
far = lambda i, j: np.linalg.norm(circle[i] - circle[j]).round(2)
print("on the clock: 23 to 0 =", far(0, 1), "  23 to 12 =", far(0, 2))

day = pd.Series(pd.to_datetime(["2026-12-24", "2026-12-28"]))
print(pd.DataFrame({"weekday": day.dt.day_name(), "month": day.dt.month,
                    "days to Christmas": (pd.Timestamp("2026-12-25") - day).dt.days}))
```
```text
as numbers:   23 to 0 = 23   23 to 12 = 11
on the clock: 23 to 0 = 0.26   23 to 12 = 1.98
    weekday  month  days to Christmas
0  Thursday     12                  1
1    Monday     12                 -3
```

As numbers, 23 is further from midnight than from noon. On the clock it is the opposite, as in reality.

The `.dt` accessor of pandas extracts pieces from a column of dates. "Days to Christmas" is a good example of a feature born from knowing the job: for a toy shop it is worth more than the month.

### Step 3: a few categories

```python
print(pd.get_dummies(pd.Series(["Rome", "Milan", "Rome", "Turin"]), dtype=int))
```
```text
   Milan  Rome  Turin
0      0     1      0
1      1     0      0
2      0     1      0
3      0     0      1
```

One column per city, a single 1 in each row. If "Bari" arrives in production, which the model has never seen, all the columns are 0: a reasonable behaviour, but one you must have decided yourself.

### Step 4: target encoding done wrong

Two thousand shops and an answer that is a coin toss: the shop has **nothing** to do with it. We compute the average answer of each shop and put it back in the rows. `link` is the correlation: 0 means no link, 1 a perfect one.

```python
shops = pd.DataFrame({"shop": rng.integers(0, 2000, n),    # 2,000 shops that have nothing to do
                      "y": rng.integers(0, 2, n)})         # with the answer: it is a coin flip
train, test = shops[:4000], shops[4000:]

def averages(keys, y, smooth=0):                           # average answer of each shop
    g = y.groupby(keys).agg(["sum", "count"])
    return (g["sum"] + smooth * y.mean()) / (g["count"] + smooth)

link = lambda a, b: np.corrcoef(a, b)[0, 1]
table = averages(train["shop"], train["y"])
known = train["shop"].map(table)
new = test["shop"].map(table).fillna(train["y"].mean())    # shops never seen: the general average
print(f"link with the answer: on training data {link(known, train['y']):.2f}, "
      f"on new data {link(new, test['y']):.2f}")
```
```text
link with the answer: on training data 0.65, on new data 0.02
```

On the training data the link is 0.65, very strong. On new data 0.02, that is nothing. With about two sales per shop, half of each average is the answer of the row itself. A model would rely on this column more than on all the others, and fail.

![The link between code and answer in the three cases](figures/target.en.svg)

*The answer was random: the only honest value is zero.*

### Step 5: target encoding done right

`fold` assigns each row a part from 0 to 4. For each part, `rest` contains all the other rows: the averages are computed there.

```python
def out_of_fold(d, smooth=20, folds=5):
    result, fold = pd.Series(0.0, index=d.index), rng.integers(0, folds, len(d))
    for f in range(folds):
        rest = d[fold != f]                                # everyone else computes your average
        code = d["shop"][fold == f].map(averages(rest["shop"], rest["y"], smooth))
        result[fold == f] = code.fillna(rest["y"].mean())
    return result

print(f"done properly: training {link(out_of_fold(train), train['y']):.2f}")
for count in (1, 10, 200):
    print(f"shop with {count:3d} sales, all frauds: code {(count + 20 * 0.1) / (count + 20):.2f}")
```
```text
done properly: training -0.00
shop with   1 sales, all frauds: code 0.14
shop with  10 sales, all frauds: code 0.40
shop with 200 sales, all frauds: code 0.92
```

The fake link is gone. Now, if a shop really were riskier, the code would say so without inflating it.

The other rows show the brake: a single fraud takes the code from 10% to 14%, ten to 40%, two hundred to 92%. You trust in proportion to the evidence.

### Step 6: the usual spend without looking at the present

`rolling("30D")` computes the average over a moving window of 30 days. The option `closed="left"` closes the window just **before** the current row.

```python
tx = pd.DataFrame({"user": ["Ada", "Ada", "Ada", "Leo", "Leo"],
                   "day": pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-20",
                                          "2026-01-02", "2026-01-03"]),
                   "amount": [10, 30, 200, 5, 7]})
by_user = tx.set_index("day").groupby("user")["amount"]
tx["with today"] = by_user.rolling("30D").mean().to_numpy()
tx["only before"] = by_user.rolling("30D", closed="left").mean().to_numpy()
tx["ratio"] = (tx["amount"] / tx["only before"]).round(1)
print(tx)
```
```text
  user        day  amount  with today  only before  ratio
0  Ada 2026-01-01      10        10.0          NaN    NaN
1  Ada 2026-01-05      30        20.0         10.0    3.0
2  Ada 2026-01-20     200        80.0         20.0   10.0
3  Leo 2026-01-02       5         5.0          NaN    NaN
4  Leo 2026-01-03       7         6.0          5.0    1.4
```

Look at Ada's payment of 200 euros. Counting today as well, the average is 80 and the ratio would be 2.5: almost normal. Counting only the past, the average is 20 and the ratio **10**.

The first rows of each customer are `NaN`, "not a number": there is no past yet. That is as it should be. A new customer *is* a piece of information, not an error to hide.

### Step 7: silence that speaks

Income has no link with fraud, but whoever steals an identity often leaves the field blank: 60% of the times against 10%.

```python
income = rng.normal(30, 8, n)                              # thousands of euros
hidden = rng.random(n) < np.where(fraud, 0.6, 0.1)         # thieves often leave it blank
seen = np.where(hidden, np.nan, income)
filled = np.where(hidden, np.nanmedian(seen[:half]), seen) # the median, from the training half
print(f"filled with the median       {quality(filled):.3f}")
print(f"plus a column 'was missing'  {quality(filled, hidden):.3f}")
```
```text
filled with the median       0.500
plus a column 'was missing'  0.749
```

Filling with the median throws everything away: 0.500, a coin. Adding the column "was missing" gets you to 0.749. The information was not in the income, it was in its **absence**.

Notice `seen[:half]`: the median is computed on the training half only. A median is learnt from the data too.

Run it: `python learn.py run 19`.

## In production

### With scikit-learn

A `ColumnTransformer` applies to each group of columns its own transformation. Inside a pipeline, everything is learnt from the training set only. `TargetEncoder` already does the out-of-fold and the brake on its own.

```python
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

prepare = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
     ["income", "ratio"]),
    (OneHotEncoder(handle_unknown="ignore"), ["city"]),        # a few values
    (TargetEncoder(smooth="auto"), ["shop"]),                  # thousands of values
)
model = make_pipeline(prepare, LogisticRegression())
model.fit(train[["income", "ratio", "city", "shop"]], train["fraud"])
```

`add_indicator=True` adds the "was missing" column, `handle_unknown="ignore"` handles cities never seen.

### A method for not getting lost

With fifty ideas and no order you end up adding everything. Better like this:

1. **talk to those who do the job** and ask "what do you look at first?". The answers are features;
2. write a one-line hypothesis for each: "whoever changed phone recently is more at risk";
3. add them **one at a time** and measure with cross-validation;
4. keep one only if the improvement exceeds the normal swing of the score;
5. now and then do the opposite: remove one and see if anything changes.

To see how much a feature counts in the finished model use **permutation importance**: shuffle the values of that column in the validation set and measure how much the score gets worse. If it does not, it was useless.

### Every feature has a cost

One more column is code to maintain, a system to query, another thing that can break at three in the morning. Keep a catalogue: name, definition, where it comes from, when it is available, who answers for it. If two teams compute "active customers" in two different ways, sooner or later they will argue about the results.

### Identical in two places

The same feature must be computed twice: in the notebook on millions of rows, and in production on a single row in a few milliseconds. If the two pieces of code differ, the results will differ. It is one of the most common failures, and we give it a whole lesson in the production module.

### What about deep learning?

With images, sound and text the network learns the features: it is one of the reasons for its success. On tables it does not, or much less. Ratios, averages over time and joining different tables remain your job.

## Where it breaks

**The ratio divides by zero.** A new customer has a usual spend of 0, and the ratio becomes infinite. Decide beforehand: a missing value, or a small number added to the denominator.

**The window includes the present.** The check is simple: the feature of a payment must not change if you modify the amount of *that* payment.

**You use today's value to judge the past.** The table says the customer is "premium", but they became so later. You need the situation as it was that day, so the history of the changes.

**A new category makes the service fail.** A shop opened yesterday has no code. Provide a fallback value, usually the general average, and try it in a test.

**You trust the importance computed by the trees.** The default one favours columns with many different values, even a random identifier. Permutation importance on the validation set is better.

**You add the customer identifier.** The model memorises people. It is fine for grouping, not as a feature.

## Key terms

| Term | What it means |
|---|---|
| Feature | A column the model uses to answer |
| Feature engineering | Building columns that make the answer easy to find |
| One-hot encoding | One column per category, with a single 1 per row |
| Target encoding | Replacing the category with the average of the answer |
| Out of fold | Computing a row's code using only the other parts of the data |
| Smoothing | Moving categories with few examples closer to the general average |
| Point-in-time | Using only what was known at that moment |
| Rolling window | A period, such as 30 days, that moves with the row |
| Median | The value in the middle when you sort the numbers |
| Permutation importance | How much worse the model gets if you shuffle a column |
| NaN | How pandas marks a missing value |

## Exercise: Features that do not look at the future

- **`point_in_time`** joins to each event the value of a feature **as it was at that moment**. The feature table contains several versions for the same customer, each with the date on which it became known: you need the last one already known at the time of the event. If it is older than `max_age`, leave it empty. *Hint: `pd.merge_asof` does almost everything, but it wants the tables sorted by date. At the end put the rows back in the original order.*
- **`trailing_sum`** adds up the values of the same customer in the period just before each event, without counting the event itself or those that happened at the same instant. *Hint: the two conditions are `time < t` and `time >= t - window`.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 19
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A shop has 3 frauds in 10 sales, the general average is 5% and $m = 20$. What is its code? *Hint: the numerator is 3 + 1.*
2. **The day of the week.** Build sine and cosine for the seven days and check that Sunday is as far from Monday as Monday is from Tuesday. *Hint: divide by 7, not by 24.*
3. **A really risky shop.** In step 4 change the data so that shops with a number below 200 have 90% of answers equal to 1. Does the out-of-fold code find it on new data? *Hint: `np.where(shops["shop"] < 200, 0.9, 0.5)`.*
4. **Time gone by.** In step 6 add "days since the last payment of the same customer". *Hint: `groupby("user")["day"].diff()`.*

**Done when** on a dataset of transactions you have written ten hypotheses, built the ten features, can say which ones stood the test, and the final model uses at most five.

## Check your understanding

**1. Why does "amount divided by usual spend" work better than "amount"?**

- **A.** Because it is a smaller number
- **B.** Because models do not accept amounts in euros
- **C.** Because it puts in a single column the comparison that matters: 200 euros is normal for some and strange for others

<details>
<summary>Answer</summary>

**C.** The feature brings into the model knowledge that you had. In the lesson the AUC goes from 0.844 to 0.994.

</details>

**2. How do you represent the hour of the day in a linear model?**

- **A.** With a number from 0 to 23
- **B.** With two columns, sine and cosine, which put it on a circle
- **C.** With the word "morning"

<details>
<summary>Answer</summary>

**B.** With a single number, 11 pm and midnight look very far apart. On the circle they are close.

</details>

**3. You replace each shop with its percentage of frauds, computed on the whole training set. Why is it a problem?**

- **A.** Because each row's percentage already contains that row's answer
- **B.** Because the percentages are too small
- **C.** Because there are too few shops

<details>
<summary>Answer</summary>

**A.** With two sales per shop, half of the average is the answer itself. The model trusts it and then fails. You compute it out of fold.

</details>

**4. You compute a customer's "average over the last 30 days" to judge a payment. What must you leave out?**

- **A.** The small payments
- **B.** Weekends
- **C.** The payment you are judging

<details>
<summary>Answer</summary>

**C.** If it is inside the average, a huge payment hides itself: it raises the value you compare it with.

</details>

**5. Income is missing in 15% of the rows. What do you do as a first attempt?**

- **A.** Delete those rows
- **B.** Fill with the training median and add a column that says "it was missing"
- **C.** Put zero

<details>
<summary>Answer</summary>

**B.** The fact that a value is missing can be the most useful information. Zero, instead, would be read as no income.

</details>

## Go deeper

- [scikit-learn: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Kaggle Learn: Feature Engineering](https://www.kaggle.com/learn/feature-engineering)
- [pandas: Time series and date functionality](https://pandas.pydata.org/docs/user_guide/timeseries.html)

---

[← 18. Rare classes and calibrated probabilities](../18-calibration-imbalance/README.md) &nbsp;·&nbsp; [20. Time series: forecasting the days ahead →](../20-time-series/README.md)
