"""Quote, copies and checkpoints

Instructions in README.md. Check your work with: python learn.py check 55
"""
import math
import pathlib

import numpy as np


def quote(params, tokens, cards, card_ops, used):
    """(card-hours, days). card_ops: operations per second promised; used: the share really reached."""
    raise NotImplementedError("your turn")


def predict(work, losses, target):
    """Loss expected with `target` operations, if log(loss) is a line in log(work)."""
    raise NotImplementedError("your turn")


def jaccard(a, b, k=3):
    """Shared groups of k consecutive lowercase words divided by all the groups. 0 if there are no groups."""

    raise NotImplementedError("your turn")


def drop_copies(pages, limit=0.5, k=3):
    """Positions of the pages to keep. A page goes away if its similarity to one already kept is >= limit."""
    raise NotImplementedError("your turn")


def best_interval(save_seconds, mtbf_hours, step_seconds):
    """How many steps between two checkpoints (rounded, at least 1)."""
    raise NotImplementedError("your turn")


def last_complete(folder):
    """Folders are called step-<number>, not always with the same digits. Complete = it contains .metadata. Path or None."""
    raise NotImplementedError("your turn")


class Resumable:
    """Endless batches of positions 0..n-1: each epoch in a new order, incomplete last batches skipped."""

    def __init__(self, n, size, seed=0):
        self.n, self.size, self.seed = n, size, seed
        self.epoch, self.batch = 0, 0

    def next(self):
        """The next batch, an array of `size` positions."""
        raise NotImplementedError("your turn")

    def state_dict(self):
        """What is needed to continue: small, and safe to write in a file."""
        raise NotImplementedError("your turn")

    def load_state_dict(self, state):
        raise NotImplementedError("your turn")
