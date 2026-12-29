"""Three sums for a real design: reference solution"""
import asyncio
import math

import numpy as np


def machines(users, per_day, peak, one_can_do, spare=1):
    """How many machines are needed at the busiest moment, plus the spare ones.
    `one_can_do`: requests per second that one machine can handle."""
    return math.ceil(users * per_day / 86_400 * peak / one_can_do) + spare


def best_threshold(score, fraud, amount, check, damage):
    """The threshold that earns the most, and how much: (threshold, gain).

    Stop the payments with score >= threshold. Each one stopped costs `check`; each honest one stopped
    also costs `damage`; each fraud stopped saves its amount. Try every score present in the data and
    not only a few round numbers; use sorting, not a loop over all pairs. If stopping never pays,
    return (inf, 0.0). With equal gain, the highest threshold wins: fewer people disturbed."""
    if len(score) == 0:
        return math.inf, 0.0
    order = np.argsort(-np.asarray(score, float), kind="stable")
    s = np.asarray(score, float)[order]
    f = np.asarray(fraud, bool)[order]
    gain = np.cumsum(np.where(f, np.asarray(amount, float)[order], -damage) - check)
    last = np.append(s[1:] != s[:-1], True)         # equal scores are stopped together
    s, gain = s[last], gain[last]
    if gain.max() <= 0:
        return math.inf, 0.0
    i = int(gain.argmax())
    return float(s[i]), float(gain[i])


async def decide(reads, model, rule, budget):
    """Answer within `budget` seconds. Return (answer, who): who is "model" or "rule".

    reads: dict name -> function that returns a coroutine. Run them all together and pass the results,
    as a dict, to `model`, which is also a coroutine function. If the time runs out or something
    raises an exception, answer with rule(), an ordinary function. No task may be left running."""
    async def work():
        async with asyncio.TaskGroup() as group:
            tasks = {name: group.create_task(read()) for name, read in reads.items()}
        return await model({name: t.result() for name, t in tasks.items()})
    try:
        return await asyncio.wait_for(work(), budget), "model"
    except Exception:
        return rule(), "rule"
