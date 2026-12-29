"""Three sums for a real design

Instructions in README.md. Check your work with: python learn.py check 58
"""
import asyncio
import math

import numpy as np


def machines(users, per_day, peak, one_can_do, spare=1):
    """How many machines are needed at the busiest moment, plus the spare ones.
    `one_can_do`: requests per second that one machine can handle."""
    raise NotImplementedError("your turn")


def best_threshold(score, fraud, amount, check, damage):
    """The threshold that earns the most, and how much: (threshold, gain).

    Stop the payments with score >= threshold. Each one stopped costs `check`; each honest one stopped
    also costs `damage`; each fraud stopped saves its amount. Try every score present in the data and
    not only a few round numbers; use sorting, not a loop over all pairs. If stopping never pays,
    return (inf, 0.0). With equal gain, the highest threshold wins: fewer people disturbed."""
    raise NotImplementedError("your turn")


async def decide(reads, model, rule, budget):
    """Answer within `budget` seconds. Return (answer, who): who is "model" or "rule".

    reads: dict name -> function that returns a coroutine. Run them all together and pass the results,
    as a dict, to `model`, which is also a coroutine function. If the time runs out or something
    raises an exception, answer with rule(), an ordinary function. No task may be left running."""
    raise NotImplementedError("your turn")
