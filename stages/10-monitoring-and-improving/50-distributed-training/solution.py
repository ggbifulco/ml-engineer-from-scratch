"""Splitting a batch without changing the result: reference solution"""
import torch


def accumulate(model, loss_fn, x, y, micro):
    """Fill .grad with the gradient of the mean loss over the whole batch, using micro-batches of at most
    `micro` rows (the last may be smaller). loss_fn returns a mean. Start from clean gradients; return the mean loss.
    """
    model.zero_grad()
    total = 0.0
    for xb, yb in zip(x.split(micro), y.split(micro)):
        loss = loss_fn(model(xb), yb) * len(xb) / len(x)
        loss.backward()
        total += loss.item()
    return total


def shard(n, workers, rank, epoch, seed=0):
    """Row indices for one worker in one epoch, like a distributed sampler.

    Shuffle range(n) with a generator seeded by seed + epoch (same order on every worker), repeat from the start
    until the length is a multiple of `workers`, then take one index every `workers`, starting at rank.
    """
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
    size = -(-n // workers) * workers
    order = order.repeat(-(-size // n))[:size]
    return order[rank::workers].tolist()


def ring_allreduce(chunks):
    """chunks[w][c]: number held by worker w for chunk c, with as many chunks as workers (n).

    Simulate a ring where each worker only sends to its right neighbour (w + 1) % n, one chunk per step:
    n - 1 steps to add up, then n - 1 to spread the totals. Return (final table, numbers sent by each worker).
    Every row must end up holding the column sums. Don't modify the input.
    """
    n, table, sent = len(chunks), [list(row) for row in chunks], 0
    for step in range(n - 1):
        moving = [((w + 1) % n, (w - step) % n, table[w][(w - step) % n]) for w in range(n)]
        for to, c, value in moving:
            table[to][c] += value
        sent += 1
    for step in range(n - 1):
        moving = [((w + 1) % n, (w + 1 - step) % n, table[w][(w + 1 - step) % n]) for w in range(n)]
        for to, c, value in moving:
            table[to][c] = value
        sent += 1
    return table, sent
