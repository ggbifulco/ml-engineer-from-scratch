"""Moving as little as possible

Instructions in README.md. Check your work with: python learn.py check 24
"""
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
    raise NotImplementedError("your turn")


def salted_join(big, small, n, hot=(), salts=1):
    """Inner join of two lists of (key, value) spread over n partitions.

    A row of `big` whose key is in `hot` goes to place((key, salt), n), with the salt going round
    0, 1, ..., salts - 1 for that key. The rows of `small` with a hot key are copied to every salt.
    The other keys go to place(key, n). Return (rows, loads): the rows (key, value of big, value of
    small), in any order, and how many rows of `big` each partition received.
    """
    raise NotImplementedError("your turn")
