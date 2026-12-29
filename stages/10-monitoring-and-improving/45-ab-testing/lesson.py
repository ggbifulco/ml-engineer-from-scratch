"""A/B tests: does the new model really help?

A more accurate model can earn less. The only way to know is to try it on half of the users. You learn to do it well: how many people you need, how long to wait and how not to fool yourself.
https://futureintelligence.space/academy/paths/ml-engineer/ab-testing
"""
import hashlib, math
import numpy as np
rng = np.random.default_rng(0)

def assign(user, experiment, share=0.5):                   # same user, always the same answer
    code = hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:8]
    return "B" if int(code, 16) / 2 ** 32 < share else "A"

print("user 7:", [assign(7, "new-ranking") for _ in range(4)])
one = [assign(u, "new-ranking") for u in range(20_000)]
two = [assign(u, "red-button") for u in range(20_000)]
print("in B:", one.count("B"), "of 20000")
both = sum(a == b == "B" for a, b in zip(one, two))
print(f"of those in B here, {both / one.count('B'):.0%} are in B in the other test too")

def analyse(bought_a, n_a, bought_b, n_b):
    a, b = bought_a / n_a, bought_b / n_b
    se = math.sqrt(a * (1 - a) / n_a + b * (1 - b) / n_b)  # standard error of the difference
    p = math.erfc(abs(b - a) / se / math.sqrt(2))          # how often chance alone does this much
    return b - a, 1.96 * se, p

for n in (500, 5000, 50_000):                              # B is really better: 10% against 11%
    effect, margin, p = analyse(rng.binomial(n, 0.10), n, rng.binomial(n, 0.11), n)
    print(f"{n:6d} per group: {effect:+.1%} ± {margin:.1%}   p = {p:.3f}")

def users_needed(p, d): return math.ceil(16 * p * (1 - p) / d ** 2)   # in each group

for d in (0.02, 0.01, 0.005):
    n = users_needed(0.10, d)
    found = np.mean([analyse(rng.binomial(n, 0.10), n, rng.binomial(n, 0.10 + d), n)[2] < 0.05
                     for _ in range(3000)])
    print(f"from 10% to {0.10 + d:.1%}: {n:6d} users per group, found {found:.0%} of the times")

def split_p(n_a, n_b):                                     # does the 50/50 split really look 50/50?
    return math.erfc(abs(n_a - n_b) / math.sqrt(n_a + n_b) / math.sqrt(2))

loyal = rng.random((2, 20_000)) < 0.3                      # A and B are identical: same shop
bought = rng.random((2, 20_000)) < np.where(loyal, 0.25, 0.03)
waited = loyal[1] | (rng.random(20_000) > 0.2)             # B is slow: some occasional ones leave
for name, b in (("everybody", bought[1]), ("those we recorded", bought[1][waited])):
    effect, margin, p = analyse(bought[0].sum(), 20_000, b.sum(), len(b))
    print(f"{name:17s} 20000/{len(b)}, effect {effect:+.1%} ± {margin:.1%}, "
          f"split check p = {split_p(20_000, len(b)):.4f}")

def false_alarms(looks, days=20, per_day=700, tests=4000): # A and B are IDENTICAL
    a = rng.binomial(per_day, 0.1, (tests, days)).cumsum(1)
    b = rng.binomial(per_day, 0.1, (tests, days)).cumsum(1)
    n = per_day * np.arange(1, days + 1)
    rate = (a + b) / (2 * n)
    z = np.abs(a - b) / n / np.sqrt(rate * (1 - rate) * 2 / n)
    when = np.linspace(days / looks, days, looks).round().astype(int) - 1
    return (z[:, when] > 1.96).any(1).mean()               # stops at the first "significant" day

for looks in (1, 2, 5, 20):
    print(f"looking {looks:2d} times: {false_alarms(looks):.0%} of false discoveries")

def cuped(now, before):                                    # removes what we already knew
    theta = np.cov(now, before)[0, 1] / before.var(ddof=1)
    return now - theta * (before - before.mean())

n = 6000
before = rng.gamma(2, 20, 2 * n)                           # euros spent the month before
now = 0.8 * before + rng.normal(10, 15, 2 * n)
now[n:] += 1.0                                             # B makes people spend one euro more
for name, y in (("as it is", now), ("with cuped", cuped(now, before))):
    effect, se = y[n:].mean() - y[:n].mean(), math.sqrt(y[:n].var() / n + y[n:].var() / n)
    print(f"{name:10s} {effect:+.2f} ± {1.96 * se:.2f} euros")
print(f"same precision with {1 - np.corrcoef(now, before)[0, 1] ** 2:.0%} of the users")

def lucky(metrics, limit, tests=20_000):                   # again no difference between A and B
    z = np.abs(rng.normal(size=(tests, metrics)))
    return (z > limit).any(1).mean()

for metrics, limit in ((1, 1.96), (20, 1.96), (20, 3.02)): # 3.02 corresponds to p = 0.05 / 20
    print(f"{metrics:2d} metrics, limit {limit}: a false success in {lucky(metrics, limit):.0%}")
