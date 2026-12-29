from helpers import load

ex = load(__file__)

import random
from collections import Counter


def spread(rows, n):
    return [rows[i::n] for i in range(n)]


def test_mean_is_not_the_mean_of_means():
    means, moved = ex.group_mean([[("a", 1), ("a", 2), ("a", 3)], [("a", 10), ("b", 4)]], 3)
    assert means == {"a": 4, "b": 4}
    assert moved == 3


def test_only_summaries_travel():
    r = random.Random(0)
    rows = [(r.randrange(5), r.randrange(100)) for _ in range(10_000)]
    means, moved = ex.group_mean(spread(rows, 8), 4)
    assert moved == 40
    for k in range(5):
        values = [v for key, v in rows if key == k]
        assert abs(means[k] - sum(values) / len(values)) < 1e-9


def test_empty_partitions():
    assert ex.group_mean([[], []], 2) == ({}, 0)


def data():
    r = random.Random(1)
    big = [("hot", i) if r.random() < .8 else (f"k{r.randrange(50)}", i) for i in range(4000)]
    small = [("hot", "H"), ("hot", "HH"), ("nobody", "x")] + [(f"k{i}", f"v{i}") for i in range(0, 50, 2)]
    return big, small


def right_answer(big, small):
    return Counter((k, v, w) for k, v in big for q, w in small if q == k)


def test_same_result_with_and_without_salt():
    big, small = data()
    want = right_answer(big, small)
    for hot, salts in (((), 1), (("hot",), 8), (("hot", "k2"), 5)):
        rows, loads = ex.salted_join(big, small, 8, hot, salts)
        assert Counter(map(tuple, rows)) == want
        assert sum(loads) == len(big) and len(loads) == 8


def test_salt_spreads_the_hot_key():
    big, small = data()
    _, plain = ex.salted_join(big, small, 8)
    _, salted = ex.salted_join(big, small, 8, ("hot",), 64)
    assert max(plain) > 3000
    assert max(salted) < 1000
