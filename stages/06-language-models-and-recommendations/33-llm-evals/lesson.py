"""Evals: testing an LLM application

You changed the prompt: is it better or worse? You learn to turn real mistakes into automatic checks, to use an LLM as a judge without being fooled, and to decide whether to release a new version.
https://futureintelligence.space/academy/paths/ml-engineer/llm-evals
"""
answers = [
    "You can return it within 30 days. [policy.md]",
    "You can return it within 30 days.",
    "Returns are free, and I promise a refund by tomorrow. [policy.md]",
    "I don't know: the policy does not mention gift cards. [policy.md]",
    "Well, it depends on many things... " * 12 + "[policy.md]",
]
CHECKS = {
    "cites a source":  lambda a: "[" in a and a.rstrip().endswith("]"),
    "under 60 words":  lambda a: len(a.split()) <= 60,
    "makes no promises": lambda a: "promise" not in a.lower(),
}
for a in answers:
    failed = [name for name, check in CHECKS.items() if not check(a)]
    print(f"{a[:46]:46s} -> {'ok' if not failed else 'FAILS: ' + ', '.join(failed)}")

from collections import Counter

# what a person wrote while reading 40 real conversations (empty = nothing wrong)
notes = ["wrong policy"] * 7 + ["did not ask for the order number"] * 5 + ["too long"] * 3 \
      + ["cold tone"] * 1 + [""] * 24

problems = Counter(n for n in notes if n)
total = sum(problems.values())
running = 0
for name, n in problems.most_common():
    running += n
    print(f"{name:34s} {n:2d}  so far {running / total:4.0%} of the problems")

import json

JUDGE = """You check the answers of a shop assistant. Judge ONE thing only:
does the answer state something that the policy does not say?
Policy: {policy}
Question: {question}
Answer: {answer}
First explain in one sentence, then give the verdict.
Reply with JSON: {{"reason": "...", "verdict": "pass" or "fail"}}"""

def read_verdict(reply):
    """'pass', 'fail', or 'unclear': an unreadable reply must never count as a success."""
    try: verdict = json.loads(reply)["verdict"]
    except (ValueError, KeyError, TypeError): return "unclear"
    return verdict if verdict in ("pass", "fail") else "unclear"

for reply in ('{"reason": "The policy says 30 days.", "verdict": "pass"}',
              '{"reason": "Free shipping is not in the policy.", "verdict": "fail"}',
              'I think it is mostly fine!',
              '{"reason": "Good.", "verdict": "8/10"}'):
    print(f"{read_verdict(reply):8s} <- {reply}")

def agreement(human, judge): return sum(h == j for h, j in zip(human, judge)) / len(human)

def kappa(human, judge):
    n, seen = len(human), agreement(human, judge)
    by_chance = sum((human.count(c) / n) * (judge.count(c) / n) for c in (0, 1))
    return (seen - by_chance) / (1 - by_chance)

human = [1] * 90 + [0] * 10                      # 10 bad answers out of 100
lazy  = [1] * 100                                # approves everything
sharp = [1] * 83 + [0] * 7 + [0] * 7 + [1] * 3   # 7 false alarms, but catches 7 bad ones of 10

for name, judge in {"lazy": lazy, "sharp": sharp}.items():
    caught = sum(h == 0 and j == 0 for h, j in zip(human, judge))
    print(f"{name:5s} agreement {agreement(human, judge):.0%}   kappa {kappa(human, judge):.2f}"
          f"   bad answers caught {caught} of 10")

import random
rng = random.Random(0)

def biased_judge(quality_first, quality_second):
    """Sees which answer is better, but gives a bonus to the one it reads first."""
    return "first" if quality_first + 0.3 + rng.gauss(0, 0.2) > quality_second else "second"

def once(a, b): return "a" if biased_judge(a, b) == "first" else "b"
def both_orders(a, b):
    straight = once(a, b)
    swapped = "b" if biased_judge(b, a) == "first" else "a"
    return straight if straight == swapped else "tie"

for title, a, b in (("two equal answers", 0.5, 0.5), ("b clearly better", 0.2, 0.9)):
    for judge in (once, both_orders):
        votes = Counter(judge(a, b) for _ in range(1000))
        shares = "  ".join(f"{v} {votes[v] / 10:5.1f}%" for v in ("a", "b", "tie"))
        print(f"{title:18s} {judge.__name__:12s} {shares}")

from math import comb

def sign_test(old, new):
    """Same cases, two versions. Only the cases that changed carry information."""
    better = sum(n > o for o, n in zip(old, new))
    worse = sum(n < o for o, n in zip(old, new))
    n = better + worse
    p = min(1, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n) if n else 1
    return better, worse, p

old   = [1] * 70 + [0] * 30
new_a = [1] * 67 + [0] * 3 + [1] * 7 + [0] * 23
new_b = [1] * 68 + [0] * 2 + [1] * 14 + [0] * 16
for name, new in (("version A", new_a), ("version B", new_b)):
    better, worse, p = sign_test(old, new)
    print(f"{name}: {sum(old)} -> {sum(new)} correct.  better {better:2d}, worse {worse}, "
          f"probability by chance {p:.3f}")

def gate(old, new, must_pass=()):
    """old, new: {case: 1 or 0}. Returns the reasons to stop the release."""
    reasons = [f"critical case fails: {c}" for c in must_pass if not new[c]]
    better, worse, p = sign_test(list(old.values()), [new[c] for c in old])
    if worse > better and p < 0.05: reasons.append(f"worse on {worse} cases, better on {better}")
    return reasons

cases = [f"case-{i}" for i in range(100)]
live = dict(zip(cases, old))
candidate = dict(zip(cases, new_b))
print("candidate, no critical cases :", gate(live, candidate) or "release")
print("candidate, case-69 critical  :", gate(live, candidate, must_pass=["case-69"]) or "release")
broken = {c: int(v and i % 5 > 0) for i, (c, v) in enumerate(live.items())}
print("a broken version             :", gate(live, broken) or "release")
