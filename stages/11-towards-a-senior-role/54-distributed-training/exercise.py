"""Splitting a batch without changing the result

Instructions in README.md. Check your work with: python learn.py check 54
"""
import torch


def accumulate(model, loss_fn, x, y, micro):
    """Fill .grad with the gradient of the mean loss over the whole batch, using micro-batches of at most
    `micro` rows (the last may be smaller). loss_fn returns a mean. Start from clean gradients; return the mean loss.
    """
    raise NotImplementedError("your turn")


def shard(n, workers, rank, epoch, seed=0):
    """Row indices for one worker in one epoch, like a distributed sampler.

    Shuffle range(n) with a generator seeded by seed + epoch (same order on every worker), repeat from the start
    until the length is a multiple of `workers`, then take one index every `workers`, starting at rank.
    """
    raise NotImplementedError("your turn")


def ring_allreduce(chunks):
    """chunks[w][c]: number held by worker w for chunk c, with as many chunks as workers (n).

    Simulate a ring where each worker only sends to its right neighbour (w + 1) % n, one chunk per step:
    n - 1 steps to add up, then n - 1 to spread the totals. Return (final table, numbers sent by each worker).
    Every row must end up holding the column sums. Don't modify the input.
    """
    raise NotImplementedError("your turn")
