"""A/B testing for models

Sample size, guardrail metrics and statistical traps.
https://futureintelligence.space/academy/paths/ml-engineer/ab-testing
"""
import hashlib, math
import numpy as np
rng = np.random.default_rng(0)

def assign(user, experiment, share=0.5):                 # stable, and independent across experiments
    h = int(hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:8], 16)
    return "B" if h / 2 ** 32 < share else "A"

def sample_size(p, d): return math.ceil(16 * p * (1 - p) / d ** 2)

def analyse(ca, na, cb, nb):
    pa, pb = ca / na, cb / nb
    pooled = (ca + cb) / (na + nb)
    z = (pb - pa) / math.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
    p = math.erfc(abs(z) / math.sqrt(2))
    half = 1.96 * math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    return pb - pa, half, p

n = sample_size(0.10, 0.01)
print(f"to detect 10% -> 11% you need {n} users per group; for 10% -> 10.5%, {sample_size(0.10, 0.005)}")

groups = [assign(u, "ranker-v2") for u in range(2 * n)]
na, nb = groups.count("A"), groups.count("B")
srm = math.erfc(abs(na - nb) / math.sqrt(na + nb) / math.sqrt(2))
print(f"split {na}/{nb}, sample ratio check p={srm:.2f} ({'ok' if srm > .001 else 'BROKEN'})")
d, half, p = analyse(rng.binomial(na, .10), na, rng.binomial(nb, .11), nb)
print(f"effect {d:+.2%} ± {half:.2%}, p={p:.4f}")

def false_alarm(peek, days=20, per_day=700, runs=2000):  # A and B are IDENTICAL here
    a = rng.binomial(per_day, .1, (runs, days)).cumsum(1); b = rng.binomial(per_day, .1, (runs, days)).cumsum(1)
    m = per_day * np.arange(1, days + 1); pool = (a + b) / (2 * m)
    z = np.abs(b - a) / m / np.sqrt(pool * (1 - pool) * 2 / m)
    return ((z > 1.96).any(1) if peek else z[:, -1] > 1.96).mean()
print(f"false alarms: one look {false_alarm(False):.0%}, looking daily {false_alarm(True):.0%}")
