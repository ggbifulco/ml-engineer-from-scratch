"""Explaining a model: Shapley values, fairness and rules

A bank says no to Marco, and Marco asks why. You build Shapley values from scratch, find what would change the answer and check whether the model treats different groups alike.
https://futureintelligence.space/academy/paths/ml-engineer/explainability-fairness
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
N = 12_000
group = rng.choice(["A", "B"], N, p=[.65, .35])             # we know it, the model will not
b = group == "B"
people = pd.DataFrame({
    "income": rng.gamma(9, 260, N) * np.where(b, .82, 1),   # euros per month
    "debt": rng.beta(2, 5, N),                              # share of income already owed
    "late": rng.poisson(.7, N),                             # late payments last year
    "years_job": rng.gamma(2, 3, N) * np.where(b, .8, 1),
    "area": np.where(rng.random(N) < .85, b, ~b).astype(int)}).round(2)     # 85% live apart
risk = (-1.6 - .0009 * (people["income"] - 2200) + 3.5 * (people["debt"] - .28)
        + .7 * people["late"] - .06 * people["years_job"])
repaid = (rng.random(N) > 1 / (1 + np.exp(-risk))).astype(int)

train, test = slice(0, 8000), slice(8000, N)
model = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=0)
model.fit(people[train], repaid[train])
chance = lambda rows: model.predict_proba(rows)[:, 1]       # probability of repaying
p = chance(people[test])
print(f"repay: {repaid.mean():.0%}   AUC {roc_auc_score(repaid[test], p):.3f}")
marco = people[test].iloc[[13]]
print(marco.to_string(index=False), f"  -> {chance(marco)[0]:.2f}")

def dependence(column, values, rows):
    """The same people, with one column changed: one curve each, and their average."""
    curves = np.array([chance(rows.assign(**{column: v})) for v in values]).T
    return curves, curves.mean(0)

some = people[test].head(300)
values = [0, 1, 2, 3, 5]
curves, average = dependence("late", values, some)
for v, a in zip(values, average):
    print(f"{v} late payments: {a:.2f}  " + "#" * round(a * 40))

from itertools import permutations

worth = {(): 50, ("ada",): 80, ("bruno",): 60, ("carla",): 50,          # what each team earns
         ("ada", "bruno"): 110, ("ada", "carla"): 80, ("bruno", "carla"): 60,
         ("ada", "bruno", "carla"): 110}

def shares(players, value):
    out, orders = dict.fromkeys(players, 0), list(permutations(players))
    for order in orders:                                    # they enter the room one by one
        inside = []
        for who in order:
            before = value[tuple(sorted(inside))]
            inside.append(who)
            out[who] += (value[tuple(sorted(inside))] - before) / len(orders)
    return out

for name, share in shares(["ada", "bruno", "carla"], worth).items():
    print(f"{name:6} {share:.0f}")

from itertools import combinations
from math import factorial

background = people[train].sample(100, random_state=0)      # 100 typical customers
columns = list(people)

def value(person, known):
    """Average prediction if we know only some columns: the rest comes from the background."""
    rows = background.copy()
    for c in known:
        rows[c] = person[c].iloc[0]
    return chance(rows).mean()

def shapley(person):
    n, phi = len(columns), {}
    v = {s: value(person, s) for k in range(n + 1) for s in combinations(columns, k)}
    for c in columns:
        others = [x for x in columns if x != c]
        phi[c] = sum(factorial(k) * factorial(n - k - 1) / factorial(n)
                     * (v[tuple(x for x in columns if x in s or x == c)] - v[s])
                     for k in range(n) for s in combinations(others, k))
    return v[()], phi

start, phi = shapley(marco)
print(f"typical customer {start:+.3f}")
for c, w in sorted(phi.items(), key=lambda t: -abs(t[1])):
    print(f"{c:10} = {marco[c].iloc[0]:8.2f}   {w:+.3f}")
print(f"total {start + sum(phi.values()):.3f}   prediction {chance(marco)[0]:.3f}")

many = [shapley(people[test].iloc[[i]])[1] for i in range(150)]
table = pd.DataFrame(many)
print("average weight, ignoring the sign:")
print(table.abs().mean().sort_values(ascending=False).round(3).to_string())

LIMIT = .75                                                 # below this, no loan
moves = {"debt": [-.05, -.1, -.15, -.2, -.3], "late": [-1, -2, -3], "income": [200, 400, 800]}

def what_would_change(person):
    """The changes that turn a no into a yes, one column or two at a time."""
    found = []
    single = [((c, m),) for c in moves for m in moves[c]]
    double = [(a[0], b[0]) for a, b in combinations(single, 2) if a[0][0] != b[0][0]]
    for change in single + double:
        new = person.copy()
        for c, m in change:
            new[c] = max(person[c].iloc[0] + m, 0)
        if chance(new)[0] >= LIMIT:
            found.append((len(change), change, chance(new)[0]))
    return found

for n, change, result in what_would_change(marco)[:4]:
    print(", ".join(f"{c} {m:+}" for c, m in change), f"-> {result:.2f}")

g, y = group[test], repaid[test]

def by_group(approved):
    for name in "AB":
        m = g == name
        print(f"  group {name}: approved {approved[m].mean():.0%}, "
              f"approved among those who repay {approved[m & (y == 1)].mean():.0%}, "
              f"repaid among the approved {y[m & approved].mean():.0%}")

print("with the area:")
by_group(p >= LIMIT)
no_area = people.drop(columns="area")
blind = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=0)
q = blind.fit(no_area[train], repaid[train]).predict_proba(no_area[test])[:, 1]
print("without the area:")
by_group(q >= LIMIT)

def profit(approved):                                       # +100 if repaid, -400 if not
    return (approved * np.where(y == 1, 100, -400)).sum()

goal = (q >= LIMIT)[(g == "A") & (y == 1)].mean()           # the treatment group A gets
limit_b = np.quantile(q[(g == "B") & (y == 1)], 1 - goal)
fair = q >= np.where(g == "B", limit_b, LIMIT)
print(f"threshold for B: {limit_b:.2f} instead of {LIMIT}")
by_group(fair)
print(f"profit with one threshold {profit(q >= LIMIT):,}   with two {profit(fair):,}")
