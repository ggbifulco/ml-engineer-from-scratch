"""Resume, choose, go back

Instructions in README.md. Check your work with: python learn.py check 46
"""
import json
import os
from pathlib import Path


def train(step, state, total, every, folder):
    """Run `state = step(state, i)` for i = 0, 1, ..., total - 1 and return the final state.

    After every `every` steps, and at the end, save {"done": steps done, "state": state} as JSON in
    folder/checkpoint.json. If that file already exists, resume from it. An interruption while saving
    must never leave a broken file: write to another file, then os.replace it."""
    raise NotImplementedError("your turn")


def cheapest(requests, seconds, wait, prices):
    """Choose how to serve a model: return (name, dollars per month).

    requests: per month. seconds: work for each. wait: how many seconds the user can wait.
    prices: {"hour": an hour of the machine, "second": a second of serverless}.
    - "batch": one machine for the hours of work needed (requests * seconds / 3600); only if
      wait >= 86400
    - "serverless": pay for the seconds of work; only if wait >= 10, because of the cold start
    - "always on": two machines for 730 hours
    With equal cost prefer the first in this list."""
    raise NotImplementedError("your turn")


class Registry:
    """Model versions numbered from 1. `metrics` is a dict in which higher is always better."""

    def __init__(self):
        self.versions = []                          # dicts: metrics, data, author, approved_by
        self.history = []                           # versions that have been champion, in order

    @property
    def champion(self):
        return self.history[-1] if self.history else None

    def register(self, metrics, data, author):
        """Add a version and return its number. ValueError if `data` (its version) is empty."""
        raise NotImplementedError("your turn")

    def approve(self, number, by, slack=0.0):
        """PermissionError if `by` is the author. ValueError if one of the champion's metrics is
        missing, or is lower than the champion's by more than `slack`."""
        raise NotImplementedError("your turn")

    def promote(self, number):
        """Make an approved version the champion. PermissionError if it is not approved."""
        raise NotImplementedError("your turn")

    def rollback(self):
        """Go back to the previous champion and return it. ValueError if there is none."""
        raise NotImplementedError("your turn")
