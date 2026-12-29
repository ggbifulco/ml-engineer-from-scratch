"""Quote, copies and checkpoints: reference solution"""
import math
import pathlib

import numpy as np


def quote(params, tokens, cards, card_ops, used):
    """(card-hours, days). card_ops: operations per second promised; used: the share really reached."""
    hours = 6 * params * tokens / (card_ops * used) / 3600
    return hours, hours / cards / 24


def predict(work, losses, target):
    """Loss expected with `target` operations, if log(loss) is a line in log(work)."""
    slope, start = np.polyfit(np.log(work), np.log(losses), 1)
    return float(np.exp(start + slope * np.log(target)))


def jaccard(a, b, k=3):
    """Shared groups of k consecutive lowercase words divided by all the groups. 0 if there are no groups."""

    def groups(s):
        w = s.lower().split()
        return {tuple(w[i : i + k]) for i in range(len(w) - k + 1)}

    x, y = groups(a), groups(b)
    return len(x & y) / len(x | y) if x | y else 0.0


def drop_copies(pages, limit=0.5, k=3):
    """Positions of the pages to keep. A page goes away if its similarity to one already kept is >= limit."""
    kept = []
    for i, p in enumerate(pages):
        if all(jaccard(p, pages[j], k) < limit for j in kept):
            kept.append(i)
    return kept


def best_interval(save_seconds, mtbf_hours, step_seconds):
    """How many steps between two checkpoints (rounded, at least 1)."""
    return max(1, round(math.sqrt(2 * save_seconds * mtbf_hours * 3600) / step_seconds))


def last_complete(folder):
    """Folders are called step-<number>, not always with the same digits. Complete = it contains .metadata. Path or None."""
    done = [p for p in pathlib.Path(folder).glob("step-*") if (p / ".metadata").exists()]
    return max(done, key=lambda p: int(p.name.split("-")[1]), default=None)


class Resumable:
    """Endless batches of positions 0..n-1: each epoch in a new order, incomplete last batches skipped."""

    def __init__(self, n, size, seed=0):
        self.n, self.size, self.seed = n, size, seed
        self.epoch, self.batch = 0, 0

    def next(self):
        """The next batch, an array of `size` positions."""
        if (self.batch + 1) * self.size > self.n:
            self.epoch, self.batch = self.epoch + 1, 0
        order = np.random.default_rng((self.seed, self.epoch)).permutation(self.n)
        out = order[self.batch * self.size : (self.batch + 1) * self.size]
        self.batch += 1
        return out

    def state_dict(self):
        """What is needed to continue: small, and safe to write in a file."""
        return {"epoch": self.epoch, "batch": self.batch}

    def load_state_dict(self, state):
        self.epoch, self.batch = state["epoch"], state["batch"]
