from helpers import load

ex = load(__file__)

import asyncio
import math
import time

import numpy as np
import pytest


def test_machines():
    assert ex.machines(3_000_000, 4, 6, 200) == 6
    assert ex.machines(100, 1, 5, 200) == 2
    assert ex.machines(86_400, 1, 2, 1, spare=0) == 2


def test_threshold_by_hand():
    score, fraud, amount = [.9, .8, .7, .2], [1, 0, 1, 0], [100, 50, 60, 10]
    assert ex.best_threshold(score, fraud, amount, 5, 20) == (.7, 125)
    assert ex.best_threshold(score, fraud, amount, 5, 100) == (.9, 95)


def test_threshold_when_it_never_pays():
    assert ex.best_threshold([.9, .1], [0, 0], [5, 5], 1, 1) == (math.inf, 0)
    assert ex.best_threshold([], [], [], 1, 1) == (math.inf, 0)


def test_equal_scores_are_stopped_together():
    t, gain = ex.best_threshold([.5, .5, .5], [1, 0, 0], [100, 1, 1], 10, 20)
    assert (t, gain) == (.5, 30)
    assert ex.best_threshold([.5, .5, .5], [1, 0, 0], [50, 1, 1], 10, 20) == (math.inf, 0)


def test_threshold_against_brute_force_and_fast():
    r = np.random.default_rng(0)
    s, a = r.random(400).round(2), r.gamma(2, 40, 400)
    f = r.random(400) < s ** 3
    gain = lambda t: np.where(f, a, -30)[s >= t].sum() - 4 * (s >= t).sum()
    t, g = ex.best_threshold(s, f, a, 4, 30)
    assert g == pytest.approx(max(gain(x) for x in s)) and gain(t) == pytest.approx(g)
    n = 300_000
    start = time.perf_counter()
    ex.best_threshold(r.random(n), r.random(n) < .1, r.random(n) * 90, 4, 5)
    assert time.perf_counter() - start < 3


def slow(value, seconds, log=None):
    async def read():
        try:
            await asyncio.sleep(seconds)
            return value
        except asyncio.CancelledError:
            if log is not None:
                log.append("cancelled")
            raise
    return read


async def score(features):
    return sum(features.values())


def test_reads_run_together():
    reads = {"a": slow(1, .15), "b": slow(2, .15), "c": slow(3, .15)}
    start = time.perf_counter()
    assert asyncio.run(ex.decide(reads, score, lambda: -1, 2)) == (6, "model")
    assert time.perf_counter() - start < .4


def test_too_slow_uses_the_rule_and_cleans_up():
    log = []

    async def main():
        out = await ex.decide({"a": slow(1, 0), "b": slow(2, 5, log)}, score, lambda: -1, .05)
        return out, len(asyncio.all_tasks())
    start = time.perf_counter()
    assert asyncio.run(main()) == ((-1, "rule"), 1)
    assert time.perf_counter() - start < 1 and log == ["cancelled"]


def test_an_error_uses_the_rule_and_stops_the_others():
    log = []

    async def broken():
        raise ConnectionError

    async def bad_model(features):
        raise ValueError

    async def main():
        first = await ex.decide({"a": broken, "b": slow(1, 5, log)}, score, lambda: 0, 9)
        second = await ex.decide({"a": slow(1, 0)}, bad_model, lambda: 0, 9)
        return first, second, len(asyncio.all_tasks())
    start = time.perf_counter()
    assert asyncio.run(main()) == ((0, "rule"), (0, "rule"), 1)
    assert time.perf_counter() - start < 2 and log == ["cancelled"]
