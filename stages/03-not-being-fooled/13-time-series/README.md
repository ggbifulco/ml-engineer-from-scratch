[ML Engineer from scratch](../../../README.md) / [Not being fooled](../README.md)

# Forecasting time series

Naive baselines, rolling validation and lag features.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/13-time-series/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/time-series)

## Why you need it

Sales, energy use, traffic, stock: nearly every business must forecast numbers over time. It is also the field where it is easiest to fool yourself, because the past resembles the future enough to make any model look good.

## How it works

A series can be seen as trend + seasonality + events + noise. The work takes three moves:

1. **Naive baseline**: last value, or the same weekday of the previous week.
2. **Rolling validation**: train up to day *t*, forecast the next ones, advance, repeat. It is the only faithful simulation.
3. **Model**: statistical (ETS, ARIMA) for a few series, gradient boosting with lag features for many series together, pre-trained models as a quick start.

To measure, **MASE** divides your error by the baseline's: below 1 you are adding value. Avoid MAPE when some values are close to zero.

## Build it

Sales with weekly seasonality, trend and promotions. We compare the baseline with boosting on lag features, advancing one week at a time.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0)

days = pd.date_range("2024-01-01", periods=730)
promo = rng.random(730) < 0.1                                    # planned, so known in advance
week = np.array([0, -5, -3, 2, 15, 40, 25])[days.day_of_week]
sales = 200 + 0.08 * np.arange(730) + week + 45 * promo + rng.normal(0, 8, 730)
df = pd.DataFrame({"y": sales, "promo": promo.astype(int), "dow": days.day_of_week}, index=days)

H = 7                                                            # we forecast 7 days ahead
for lag in (7, 14, 21, 28): df[f"lag{lag}"] = df["y"].shift(lag)
df["promo_lag7"] = df["promo"].shift(7)                          # was last week inflated by a promo?
df["level"] = df["y"].shift(H).rolling(28).mean()                # recent level, using only the past
features = [c for c in df if c != "y"]
df = df.dropna()

def rolling_eval(start, step=H):
    err_model, err_naive = [], []
    for t in range(start, len(df) - H + 1, step):
        tr, te = df.iloc[:t], df.iloc[t:t + H]
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=0)
        m.fit(tr[features], tr["y"] - tr["level"])               # predict the gap from the level:
        pred = m.predict(te[features]) + te["level"]             # trees cannot extrapolate a trend
        err_model += list((pred - te["y"]).abs()); err_naive += list((te["lag7"] - te["y"]).abs())
    return np.mean(err_model), np.mean(err_naive)

model, naive = rolling_eval(start=500)
print(f"same day last week: {naive:.1f}   boosting: {model:.1f}   ratio {model / naive:.2f} (below 1 adds value)")
print("unavoidable error with this noise is about", round(8 * np.sqrt(2 / np.pi), 1))
```

Run it: `python learn.py run 13`. On a laptop CPU it prints (times will differ):

```text
same day last week: 15.7   boosting: 8.1   ratio 0.51 (below 1 adds value)
unavoidable error with this noise is about 6.4
```

## In production

Whoever decides stock levels needs an interval, not a number: use quantile loss to predict the 10th, 50th and 90th percentile and check that they contain the expected share of cases. New series with no history are forecast by imitating similar ones. Record forecasts when you make them, do not reconstruct them later.

## Where it breaks

- **The deceptive chart.** A model copying yesterday looks perfect to the eye: it is just one day late.
- **Unavailable future features.** You do not have tomorrow's actual weather: train on forecasts, not on observations.
- **Structural breaks.** A pandemic or a new competitor makes earlier history misleading.

## Exercise: Intervals that keep their promise

"Tomorrow 120" is worth little without "between 100 and 145, eight times out of ten". Compare forecasts with a scale-free error, then build a conformal interval, which covers as promised whatever the model.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 13
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Forecast electricity use or bike-share rides from public data. **Done when** you beat the seasonal baseline over at least 12 rolling windows and the 80% interval contains between 75 and 85% of actual values.

## Check your understanding

**1. First model to try on daily sales?**

- **A.** A transformer
- **B.** The value from the same weekday last week
- **C.** The mean of all history

<details>
<summary>Answer</summary>

**B.** The seasonal baseline is free and surprisingly hard to beat.

</details>

**2. You forecast 7 days ahead. What is the smallest lag you can use as a feature?**

- **A.** 1 day
- **B.** 3 days
- **C.** 7 days

<details>
<summary>Answer</summary>

**C.** At prediction time more recent values do not exist yet.

</details>

## Go deeper

- [Forecasting: Principles and Practice (free book)](https://otexts.com/fpp3/)
- [Nixtla: open source forecasting libraries](https://nixtlaverse.nixtla.io/)

---

[← 12. Building features that matter](../12-feature-engineering/README.md) &nbsp;·&nbsp; [14. A complete neural network in NumPy →](../../04-essential-deep-learning/14-neural-network/README.md)
