"""Forecasting time series

Naive baselines, rolling validation and lag features.
https://futureintelligence.space/academy/paths/ml-engineer/time-series
"""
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
