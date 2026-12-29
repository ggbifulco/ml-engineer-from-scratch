[ML Engineer from scratch](../../../README.md) / [Evaluating a model properly](../README.md)

# Time series: forecasting the days ahead

How many loaves should you bake next week? You take sales apart, build a model that beats the naive rule and turn the forecast into a decision, with its margin of error.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/20-time-series/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/time-series)

## Why you need it

It is six in the evening and a baker has to order flour for next week. If they order too little, on Saturday they will be out of bread by eleven. If they order too much, they will throw it away. They need a number: how many loaves will I sell each day?

It is one of the most common questions in companies. How many parcels will arrive, how much power will be needed, how many calls the switchboard will get. The data all have the same shape: one value after another, in order of time. It is called a **time series**.

It is also a field where it is very easy to fool yourself. The past looks enough like the future to make any model seem good. You draw a chart with the real curve and the forecast one, they almost overlap, and you think you have made it. Often the model is only repeating yesterday's value.

In this lesson you will follow the bakery from start to finish. You will learn:

- to take a series apart into simpler pieces;
- to set the opponent to beat;
- to test a model the way it will really be used;
- to say how wrong the forecast can be;
- to go from the forecast to the decision.

## How it works

### Three pieces in one

A bakery's sales go up and down in a seemingly confused way. But if you look closely they are the sum of three things:

$$
y_t = T_t + S_t + R_t
$$

$y_t$ are the sales of day $t$. $T_t$ is the **trend**, the slow movement: the bakery grows a little every month. $S_t$ is the **seasonality**, what repeats at fixed intervals: on Saturdays you sell more. $R_t$ is the **remainder**, everything the first two do not explain.

![Sales taken apart into trend, weekday effect and remainder](figures/parts.en.svg)

*Each box has its own scale. The spikes left at the bottom are almost all days with an offer.*

There can be more than one seasonality: the hour of the day, the day of the week, the month. And looking at the remainder is instructive: if you still see a shape in it, there is something you have not understood.

### The opponent to beat

Before the model, choose a **baseline**: a forecast that costs nothing.

- **Naive**: tomorrow will be like today.
- **Seasonal naive**: next Saturday will be like last Saturday.

Then measure everyone with the same yardstick, for example the **mean absolute error** (MAE): by how many loaves you are off on average, ignoring the sign. And compare:

$$
\text{relative error} = \frac{\text{MAE of the model}}{\text{MAE of the naive forecast}}
$$

Below 1 the model adds something. At 0.5 it halves the error. Above 1 you are paying a computer to do worse than "like last week". A widely used version, the **MASE**, puts in the denominator the naive error measured on the past: that way you can compare different series.

Avoid instead the percentage error (MAPE) when values can be close to zero: being off by 2 loaves when you sold 1 makes "200% error", and that day ruins the average of the whole year.

### The chart trick

![A delayed copy looks like a perfect forecast](figures/copycat.en.svg)

*The blue line is the orange line shifted by one day. It forecasts nothing, yet it convinces the eye.*

That is why you do not judge a forecast by looking at the chart, but by comparing it with the baseline.

### Testing as in reality

Splitting the days at random, as you saw in the first lesson of the module, is cheating. The honest test is called **walk-forward validation**:

![Validation moving forward week by week](figures/walk.en.svg)

*In each round the model only knows the past, forecasts a week, then that week becomes the past.*

One detail decides everything: the **horizon**, that is how far in advance you need the forecast. The baker orders a week ahead. When they forecast Saturday, the last day they know is last Saturday. So no feature can use data more recent than 7 days.

### Two families of models

**Statistical models.** They work on one series at a time. The simplest is **exponential smoothing**: keep a level, and every day move it a little towards what happened.

$$
\text{level}_{t+1} = \text{level}_t + \alpha \,(y_t - \text{level}_t)
$$

$\alpha$ (alpha) is between 0 and 1 and says how much you trust the last value. With 0.05 you change your mind slowly, with 0.9 you chase every jump.

![Smoothing with a small and a large alpha](figures/alpha.en.svg)

*If the data are noisy, calm pays. If the world changes fast, chasing pays.*

Adding trend and seasonality gives the **ETS** family. **ARIMA** is another classic family, which forecasts from recent values and errors.

**Table models.** You turn the series into a table: each row is a day, the columns are the sales of 7, 14, 21 days before (the **lags**), the day of the week, the offers. Then you use gradient boosting. It is the most common choice when there are many series, for example 5,000 products in 200 shops, because a single model learns from all of them.

With trees you need one precaution. They always answer with averages of examples already seen, so they cannot go beyond the historical maximum. If sales are growing, you ask the model for the **difference** from the recent level, and then add it to that level.

### One number is not enough

"Saturday 290 loaves" is an incomplete forecast. "Between 278 and 302, eight times out of ten" is far more useful. A simple way to get it is to look at the errors made in the past: if in 80% of the cases you were off by 12 loaves or less, the band is the forecast plus or minus 12.

![Six weeks of forecasts with the 80% band](figures/forecast.en.svg)

*Points outside the band are not a defect: at 80%, one in five must fall out.*

### From the forecast to the decision

The step almost everyone forgets. If running out of bread costs as much as throwing it away, bake the forecast. But if the costs differ, do not. The best quantity is a **quantile**, the value below which a certain share of the cases falls:

$$
q = \frac{\text{cost of having too little}}{\text{cost of having too little} + \text{cost of having too much}}
$$

With 2 euros against 0.50 it is $2/2.5 = 0.8$: bake enough to last 8 days out of 10. It is the same reasoning as the fraud threshold: costs decide where to stand.

## Build it

### Step 1: two years of bread

We build the data ourselves, so we know the truth: 200 loaves to start with, slow growth, an effect for each day of the week, 45 more loaves on days with an offer and a bit of chance. Then we measure the two naive forecasts.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

days = pd.date_range("2024-01-01", periods=730)            # two years of a bakery
promo = (rng.random(730) < 0.1).astype(int)                # days with an offer, planned in advance
weekly = np.array([0, -5, -3, 2, 15, 40, 25])              # Monday to Sunday
y = 200 + 0.08 * np.arange(730) + weekly[days.day_of_week] + 45 * promo + rng.normal(0, 8, 730)

mae = lambda errors: np.abs(errors).mean()                 # mean absolute error
for name, lag in {"yesterday": 1, "seven days ago": 7}.items():
    print(f"repeat {name:14s} average error {mae(y[lag:] - y[:-lag]):.1f} loaves")
```
```text
repeat yesterday      average error 20.7 loaves
repeat seven days ago average error 15.4 loaves
```

"Like seven days ago" is off by 15.4 loaves, "like yesterday" by 20.7: the day of the week matters. The opponent to beat is 15.4.

### Step 2: taking it apart

A 7-day moving average always contains one Monday, one Tuesday and so on: the weekday effect cancels out and the trend remains. `center=True` takes three days before and three after, so it is fine for *understanding* the past, not for forecasting. Then, for each day of the week, we average how far it is from the trend.

```python
trend = pd.Series(y).rolling(7, center=True).mean().to_numpy()   # a full week cancels the weekdays
ok = ~np.isnan(trend)
gap = y - trend
season = np.array([gap[ok & (days.day_of_week == d)].mean() for d in range(7)])
rest = gap - season[days.day_of_week]
print("trend, start and end:", trend[ok][[0, -1]].round(0))
print("Monday to Sunday:", season.round(0))
print("what is left:", np.nanstd(rest[promo == 0]).round(1), "on normal days")
```
```text
trend, start and end: [222. 274.]
Monday to Sunday: [-13. -17. -13.  -8.   5.  30.  16.]
what is left: 8.6 on normal days
```

On Saturdays you sell 30 loaves more than average, on Tuesdays 17 fewer. We had put 40 and −5: the numbers are about 10 lower because they are distances from the average, and the average of the effects we chose is exactly 10.6. It adds up.

What is left swings by 8.6 loaves. The real noise was 8: we have understood almost everything.

### Step 3: exponential smoothing

With the weekday effect removed, we try four values of $\alpha$. Each forecast only uses the days before: `out.append(level)` comes **before** the update.

```python
def smooth(y, alpha):                                      # the forecast for tomorrow, day by day
    level, out = y[0], []
    for value in y:
        out.append(level)
        level = level + alpha * (value - level)            # move a little towards what happened
    return np.array(out)

flat = y - season[days.day_of_week]                          # sales without the weekday effect
for alpha in (0.02, 0.1, 0.3, 0.9):
    print(f"alpha {alpha:.2f}: average error {mae((flat - smooth(flat, alpha))[100:]):.1f}")
```
```text
alpha 0.02: average error 9.9
alpha 0.10: average error 10.5
alpha 0.30: average error 11.4
alpha 0.90: average error 14.1
```

Calm wins: 9.9 with $\alpha = 0.02$, 14.1 with 0.9. In this bakery the level changes slowly and the days are noisy. With three lines of code we are already well below 15.4.

A warning: these are forecasts for the **day after**, and the weekday effect was computed on all the data. The honest test comes in step 5.

### Step 4: the table

`shift(7)` moves the column down by seven rows: next to each day appears the value of a week before. `level` is the 28-day average, but stopped a week ago: first shift, then average.

```python
HORIZON = 7                                                # we order flour a week ahead
df = pd.DataFrame({"y": y, "promo": promo, "weekday": days.day_of_week}, index=days)
for lag in (7, 14, 21, 28):
    df[f"lag {lag}"] = df["y"].shift(lag)                  # sales of `lag` days before
df["promo last week"] = df["promo"].shift(7)
df["level"] = df["y"].shift(HORIZON).rolling(28).mean()    # recent average, a week old
df = df.dropna()
print(df.iloc[0].round(0).to_string())
```
```text
y                  222.0
promo                0.0
weekday              6.0
lag 7              218.0
lag 14             266.0
lag 21             281.0
lag 28             232.0
promo last week      0.0
level              219.0
```

Read this row as the baker would. It is Sunday (day 6, because Monday is 0). Last Sunday they sold 218, the one before 266. Last week there was no offer, and there is none today. The recent average is 219. How many will they sell? In reality 222.

The column "promo last week" is important: if there had been an offer last Sunday, that 218 would be inflated and the model must know.

### Step 5: the honest test

In each round: all the past in `past`, the next seven days in `week`. The model learns how far sales are from the recent level, and in the end the level is added back.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
inputs = [c for c in df if c != "y"]

def walk_forward(start):
    rows = []
    for t in range(start, len(df) - HORIZON + 1, HORIZON): # one week at a time
        past, week = df.iloc[:t], df.iloc[t:t + HORIZON]
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=0)
        model.fit(past[inputs], past["y"] - past["level"]) # learn the gap from the recent level
        rows.append(pd.DataFrame({"y": week["y"], "naive": week["lag 7"],
                                  "model": week["level"] + model.predict(week[inputs])}))
    return pd.concat(rows)

result = walk_forward(start=450)
print(f"{len(result) // 7} weeks of forecasts")
for name in ("naive", "model"):
    e = mae(result["y"] - result[name])
    share = e / mae(result["y"] - result["naive"])
    print(f"{name:6s} average error {e:.1f}, compared with naive {share:.2f}")
print(f"nobody can go below {8 * np.sqrt(2 / np.pi):.1f}")
```
```text
35 weeks of forecasts
naive  average error 15.4, compared with naive 1.00
model  average error 7.9, compared with naive 0.51
nobody can go below 6.4
```

For 35 weeks in a row the model is off by 7.9 loaves on average, against 15.4 for the naive rule: **half**. And it cannot go below 6.4, because that part is pure chance.

That limit can only be computed with fake data. In reality you do not know it, but it exists: if after three months of work the error no longer drops, maybe you have reached it.

### Step 6: how wrong it can be

We use the errors of the first 20 weeks to decide the width of the band, and the last 15 to check whether the promise is kept.

```python
errors = (result["y"] - result["model"]).to_numpy()
old, recent = errors[:140], errors[140:]                   # measure on old, check on recent
for coverage in (0.5, 0.8, 0.95):
    width = np.quantile(np.abs(old), coverage)
    print(f"promised {coverage:.0%}: plus or minus {width:4.1f}, "
          f"it held {np.mean(np.abs(recent) <= width):.0%} of the times")
```
```text
promised 50%: plus or minus  6.9, it held 51% of the times
promised 80%: plus or minus 12.2, it held 73% of the times
promised 95%: plus or minus 19.0, it held 95% of the times
```

The 50% and the 95% bands keep their promise. The 80% one held 73% of the times, a little less than it should. With 105 days that is a possible swing, but if it went on for months it would mean the errors are growing and the band must be widened.

### Step 7: how many to bake

A missed sale costs 2 euros, a wasted loaf 50 cents. `extra` is how many loaves to add to the forecast, chosen on the old errors and checked on the recent ones.

```python
COST_SHORT, COST_LEFT = 2.0, 0.5                           # euros: a missed sale, a wasted loaf
q = COST_SHORT / (COST_SHORT + COST_LEFT)
def cost(extra): return np.where(recent > extra, (recent - extra) * COST_SHORT,
                                 (extra - recent) * COST_LEFT).mean()
extra = np.quantile(old, q)
print(f"best quantile {q:.0%}: bake {extra:.1f} loaves more than the forecast")
print(f"cost a day: baking the forecast {cost(0):.2f} euros, a bit more {cost(extra):.2f}")
```
```text
best quantile 80%: bake 9.4 loaves more than the forecast
cost a day: baking the forecast 10.89 euros, a bit more 6.77
```

By baking 9 more loaves the cost drops from 10.89 to 6.77 euros a day, 38% less. The forecast stayed the same: it is the **decision** that improved.

![The cost as extra loaves change](figures/asymmetric.en.svg)

*The curve rises faster on the left, where you run out of bread.*

Run it: `python learn.py run 20`.

## In production

### Forecasting a quantile directly

In step 7 we added the same quantity every day. But Saturday is more uncertain than Tuesday. Gradient boosting can learn a different quantile for each situation, with the **quantile loss**, which punishes errors above and below differently.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

models = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q).fit(X_past, y_past)
          for q in (0.1, 0.5, 0.9)}
low, middle, high = (models[q].predict(X_next) for q in (0.1, 0.5, 0.9))

splits = TimeSeriesSplit(n_splits=10, test_size=7)             # ten weeks, always in the future
scores = cross_val_score(models[0.5], X, y, cv=splits, scoring="neg_mean_absolute_error")
```

### Which tool to choose

| Situation | Where to start |
|---|---|
| One series, a few years of data | Seasonal naive, then ETS or ARIMA with `statsforecast` |
| Thousands of similar series | Gradient boosting on lags, with `mlforecast` or by hand |
| Many data, complex relations | Neural networks for time series |
| Very little time or new series | A pre-trained model, always compared with the naive one |

**Pre-trained models** for time series work like LLMs: they have seen millions of series and forecast yours without training. They are an excellent second opponent. They do not always win, especially if you have information they do not see, such as offers.

### Save the forecast when you make it

Every Monday write in a table: date, day forecast, value, band, version of the model. Do not rebuild it later: historical data get corrected, and in six months you would not get the same numbers. That table is the only proof of what your model is really worth.

### Events and new products

Holidays, strikes, matches, closures: keep a calendar and use it as a feature. For a new product, with no history, start from similar products and widen the band. After a few weeks you will have enough data of its own.

### When the total does not add up

If you forecast each shop separately and then the company total, the two will not match. Decide a rule: usually you forecast the level at which the decision is taken, and get the others by adding up.

## Where it breaks

**A feature arrives too late.** `shift(1)` is fine in the notebook, but if you order seven days ahead you do not have yesterday's value yet. The minimum shift is the horizon.

**You use the real weather.** In the history you have the measured temperature, but for next Saturday you will only have a weather forecast. Train the model on the forecasts of the time, not on the measurements.

**You confuse sales and demand.** If the bread is gone by eleven, you sold 200 loaves but people wanted 260. The model learns 200 and next time you will run out again. Mark the days when you sold out.

**You evaluate on a single week.** A week can be lucky. You need at least ten windows or so, better if they cover different times of the year.

**The world changes and the model does not.** A supermarket opens across the street. The two years of history tell of a neighbourhood that is gone. Give more weight to recent data and check the error every week.

**You correct the forecast by hand without writing it down.** Those who know the neighbourhood sometimes know things the model does not. But if corrections are not recorded, you will never know whether they help or harm.

## Key terms

| Term | What it means |
|---|---|
| Time series | A row of values in order of time |
| Trend | The slow movement, up or down |
| Seasonality | What repeats at fixed intervals, like the week |
| Naive baseline | A free forecast, such as "same as seven days ago" |
| MAE | How far off you are on average, ignoring the sign |
| MASE | The error divided by that of the naive forecast on the past |
| Horizon | How far in advance the forecast is needed |
| Walk-forward validation | Learn from the past, forecast the next period, move on |
| Lag | The value of some days before, used as a feature |
| Exponential smoothing | A level that moves a little every day towards the last value |
| Quantile | The value below which a certain share of the cases falls |
| Quantile loss | The loss that teaches how to forecast a quantile |

## Exercise: Judging a forecast and its band

- **`mase`** divides your average error by that of the seasonal naive forecast, measured on the past. Below 1 you do better than "like last week". *Hint: the naive error compares `history[season:]` with `history[:-season]`.*
- **`pinball`** is the quantile loss. If you forecast the 0.8 quantile, being below the true value costs 0.8 per unit, being above it 0.2. *Hint: one `np.maximum` between two expressions is enough.*
- **`conformal`** builds a band around each forecast from past errors. The width is the error at a precise position in the ranking: `ceil((n + 1) * coverage)`. That `+ 1` is what makes the promise hold even with few data. If the position exceeds `n`, you do not have enough errors to promise that much: the band is infinite.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 20
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** The level is 200, today you sold 220 and $\alpha = 0.1$. What is the forecast for tomorrow? And with $\alpha = 0.9$? *Hint: the error is 20.*
2. **Reversed costs.** A missed cake costs 5 euros, a wasted one 15. Which quantile is best? Check with step 7. *Hint: this time `extra` will be negative.*
3. **What really counts?** In step 5 remove one column at a time and see how much worse the error gets. *Hint: start with "promo".*
4. **A competitor.** Take 40 loaves a day off the sales from day 600 on and try again. How many weeks does the model need to recover? *Hint: compute the error week by week with `groupby`.*

**Done when** on public data, such as the rentals of a bike sharing service, you beat the seasonal naive forecast on at least 12 walk-forward windows and the 80% band contains between 75 and 85% of the real values.

## Check your understanding

**1. Why start from a naive forecast, such as "same as seven days ago"?**

- **A.** Because it is always the best
- **B.** Because it says what the model is really worth: if it does not beat it, it is useless
- **C.** Because the law requires it

<details>
<summary>Answer</summary>

**B.** An error of 7.9 loaves says nothing on its own. Knowing that the naive rule is off by 15.4 gives it a meaning.

</details>

**2. You order flour seven days ahead. Which information can you use to forecast Saturday's sales?**

- **A.** Friday's sales
- **B.** Saturday morning's sales
- **C.** Last Saturday's sales and the offers already planned

<details>
<summary>Answer</summary>

**C.** When you decide, Friday has not happened yet. The offers are known, because you planned them.

</details>

**3. What does walk-forward validation do?**

- **A.** It shuffles the days and keeps a fifth for the test
- **B.** It trains on the past, forecasts the next period, moves on and repeats
- **C.** It forecasts the whole year in one go

<details>
<summary>Answer</summary>

**B.** It is what will really happen: each week you know everything up to today and nothing after.

</details>

**4. Why do we ask the tree model for the difference from the recent level instead of the sales?**

- **A.** Because trees cannot go beyond values already seen, and sales are growing
- **B.** Because sales are negative
- **C.** Because the file gets smaller that way

<details>
<summary>Answer</summary>

**A.** A tree answers with averages of past examples. If next month will be the best ever, on its own it cannot say so.

</details>

**5. Running out of bread costs 2 euros a loaf, throwing it away 0.50. How much should you bake?**

- **A.** Exactly the forecast
- **B.** A bit less than the forecast
- **C.** A bit more: the 80% quantile

<details>
<summary>Answer</summary>

**C.** 2 / (2 + 0.5) = 0.8. If one mistake costs four times the other, you lean towards the cheap one.

</details>

## Go deeper

- [Forecasting: Principles and Practice (free book)](https://otexts.com/fpp3/)
- [scikit-learn: Lagged features for time series forecasting](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html)
- [Nixtla: open source forecasting libraries](https://nixtlaverse.nixtla.io/)

---

[← 19. Feature engineering: giving the model the right questions](../19-feature-engineering/README.md) &nbsp;·&nbsp; [21. Anomaly detection: finding what should not be there →](../21-anomaly-detection/README.md)
