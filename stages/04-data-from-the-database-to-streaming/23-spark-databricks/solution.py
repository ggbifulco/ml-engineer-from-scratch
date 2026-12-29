"""Moving as little as possible: reference solution"""
from zlib import crc32


def place(key, n):
    """The partition where a key goes: the same in every run (Python's own hash is not)."""
    return crc32(repr(key).encode()) % n


def group_mean(partitions, n):
    """Mean of the values of each key, as Spark computes it.

    `partitions` is a list of lists of (key, value). Each partition first sums up its own rows into one
    (key, sum, count) per key; only these summaries travel, to partition place(key, n).
    Return (means, moved): a dict key -> mean and the number of summaries that travelled.
    """
    arrived, moved = [{} for _ in range(n)], 0
    for rows in partitions:
        local = {}
        for key, value in rows:
            total, count = local.get(key, (0, 0))
            local[key] = total + value, count + 1
        for key, (total, count) in local.items():
            there = arrived[place(key, n)]
            old = there.get(key, (0, 0))
            there[key] = old[0] + total, old[1] + count
            moved += 1
    return {k: t / c for part in arrived for k, (t, c) in part.items()}, moved


def salted_join(big, small, n, hot=(), salts=1):
    """Inner join of two lists of (key, value) spread over n partitions.

    A row of `big` whose key is in `hot` goes to place((key, salt), n), with the salt going round
    0, 1, ..., salts - 1 for that key. The rows of `small` with a hot key are copied to every salt.
    The other keys go to place(key, n). Return (rows, loads): the rows (key, value of big, value of
    small), in any order, and how many rows of `big` each partition received.
    """
    left, right, turn = [[] for _ in range(n)], [{} for _ in range(n)], dict.fromkeys(hot, 0)
    for key, value in big:
        salted = key
        if key in turn:
            salted = key, turn[key]
            turn[key] = (turn[key] + 1) % salts
        left[place(salted, n)].append((salted, key, value))
    for key, value in small:
        for salted in ([(key, s) for s in range(salts)] if key in turn else [key]):
            right[place(salted, n)].setdefault(salted, []).append(value)
    rows = [(key, value, other) for part, table in zip(left, right)
            for salted, key, value in part for other in table.get(salted, [])]
    return rows, [len(part) for part in left]
