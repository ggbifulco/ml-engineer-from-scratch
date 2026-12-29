"""Designing an ML system from start to finish

"We want to stop fraud with AI." Where do you start? A method in eight steps, with the sums to do at each one, applied to two complete cases. It is also the question they ask in interviews.
https://futureintelligence.space/academy/paths/ml-engineer/ml-system-design
"""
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

print("frauds in all:", fraud.sum())
capacity = 600                                              # checks the office can really do
by_rule = np.argsort(-amount)[:capacity]                    # no machine learning at all
by_model = np.argsort(-score)[:capacity]
by_value = np.argsort(-score * amount)[:capacity]           # expected loss: chance x amount
for name, chosen in (("largest amounts", by_rule), ("model score", by_model),
                     ("score x amount", by_value)):
    print(f"{name:16} frauds {fraud[chosen].sum():3}   money saved "
          f"{amount[chosen][fraud[chosen]].sum():8,.0f} euros")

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

popularity = 1 / np.arange(1, 1_000_001) ** 0.9             # who asks: a few people very often
popularity /= popularity.sum()
for days_active, name in ((.05, "5% of the users come back each day"), (.6, "60% come back")):
    users = 1_000_000
    batch = users                                           # one prediction per user, every night
    online = users * days_active * 3                        # three visits each
    print(f"{name}: nightly {batch:,} predictions, on request {online:,.0f}")
hits = {k: popularity[:k].sum() for k in (1_000, 50_000)}
print("a cache with the most requested:", {k: f"{v:.0%}" for k, v in hits.items()})

options = {                                                 # marks from 1 to 5, given by the team
    "rules only":            {"value": 2, "time": 5, "cost": 5, "risk": 4},
    "batch model, nightly":  {"value": 3, "time": 4, "cost": 4, "risk": 4},
    "real-time model":       {"value": 5, "time": 2, "cost": 2, "risk": 3}}
for name, weights in {"startup, 3 people": {"value": 2, "time": 4, "cost": 3, "risk": 1},
                      "bank with a team": {"value": 5, "time": 1, "cost": 1, "risk": 3}}.items():
    marks = {o: sum(v[k] * w for k, w in weights.items()) / sum(weights.values())
             for o, v in options.items()}
    print(name, "->", max(marks, key=marks.get), {k: round(v, 1) for k, v in marks.items()})
