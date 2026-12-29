"""Time series: forecasting the days ahead

How many loaves should you bake next week? You take sales apart, build a model that beats the naive rule and turn the forecast into a decision, with its margin of error.
https://futureintelligence.space/academy/paths/ml-engineer/time-series
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

days = pd.date_range("2024-01-01", periods=730)            # two years of a bakery
promo = (rng.random(730) < 0.1).astype(int)                # days with an offer, planned in advance
weekly = np.array([0, -5, -3, 2, 15, 40, 25])              # Monday to Sunday
y = 200 + 0.08 * np.arange(730) + weekly[days.day_of_week] + 45 * promo + rng.normal(0, 8, 730)

mae = lambda errors: np.abs(errors).mean()                 # mean absolute error
for name, lag in {"yesterday": 1, "seven days ago": 7}.items():
    print(f"repeat {name:14s} average error {mae(y[lag:] - y[:-lag]):.1f} loaves")

trend = pd.Series(y).rolling(7, center=True).mean().to_numpy()   # a full week cancels the weekdays
ok = ~np.isnan(trend)
gap = y - trend
season = np.array([gap[ok & (days.day_of_week == d)].mean() for d in range(7)])
rest = gap - season[days.day_of_week]
print("trend, start and end:", trend[ok][[0, -1]].round(0))
print("Monday to Sunday:", season.round(0))
print("what is left:", np.nanstd(rest[promo == 0]).round(1), "on normal days")

def smooth(y, alpha):                                      # the forecast for tomorrow, day by day
    level, out = y[0], []
    for value in y:
        out.append(level)
        level = level + alpha * (value - level)            # move a little towards what happened
    return np.array(out)

flat = y - season[days.day_of_week]                          # sales without the weekday effect
for alpha in (0.02, 0.1, 0.3, 0.9):
    print(f"alpha {alpha:.2f}: average error {mae((flat - smooth(flat, alpha))[100:]):.1f}")

HORIZON = 7                                                # we order flour a week ahead
df = pd.DataFrame({"y": y, "promo": promo, "weekday": days.day_of_week}, index=days)
for lag in (7, 14, 21, 28):
    df[f"lag {lag}"] = df["y"].shift(lag)                  # sales of `lag` days before
df["promo last week"] = df["promo"].shift(7)
df["level"] = df["y"].shift(HORIZON).rolling(28).mean()    # recent average, a week old
df = df.dropna()
print(df.iloc[0].round(0).to_string())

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

errors = (result["y"] - result["model"]).to_numpy()
old, recent = errors[:140], errors[140:]                   # measure on old, check on recent
for coverage in (0.5, 0.8, 0.95):
    width = np.quantile(np.abs(old), coverage)
    print(f"promised {coverage:.0%}: plus or minus {width:4.1f}, "
          f"it held {np.mean(np.abs(recent) <= width):.0%} of the times")

COST_SHORT, COST_LEFT = 2.0, 0.5                           # euros: a missed sale, a wasted loaf
q = COST_SHORT / (COST_SHORT + COST_LEFT)
def cost(extra): return np.where(recent > extra, (recent - extra) * COST_SHORT,
                                 (extra - recent) * COST_LEFT).mean()
extra = np.quantile(old, q)
print(f"best quantile {q:.0%}: bake {extra:.1f} loaves more than the forecast")
print(f"cost a day: baking the forecast {cost(0):.2f} euros, a bit more {cost(extra):.2f}")
