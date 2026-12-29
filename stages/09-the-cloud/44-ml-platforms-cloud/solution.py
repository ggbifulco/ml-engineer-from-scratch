"""Resume, choose, go back: reference solution"""
import json
import os
from pathlib import Path


def train(step, state, total, every, folder):
    """Run `state = step(state, i)` for i = 0, 1, ..., total - 1 and return the final state.

    After every `every` steps, and at the end, save {"done": steps done, "state": state} as JSON in
    folder/checkpoint.json. If that file already exists, resume from it. An interruption while saving
    must never leave a broken file: write to another file, then os.replace it."""
    file, start = Path(folder) / "checkpoint.json", 0
    if file.exists():
        saved = json.loads(file.read_text())
        start, state = saved["done"], saved["state"]
    for i in range(start, total):
        state = step(state, i)
        if (i + 1) % every == 0 or i + 1 == total:
            temporary = file.with_suffix(".tmp")
            temporary.write_text(json.dumps({"done": i + 1, "state": state}))
            os.replace(temporary, file)
    return state


def cheapest(requests, seconds, wait, prices):
    """Choose how to serve a model: return (name, dollars per month).

    requests: per month. seconds: work for each. wait: how many seconds the user can wait.
    prices: {"hour": an hour of the machine, "second": a second of serverless}.
    - "batch": one machine for the hours of work needed (requests * seconds / 3600); only if
      wait >= 86400
    - "serverless": pay for the seconds of work; only if wait >= 10, because of the cold start
    - "always on": two machines for 730 hours
    With equal cost prefer the first in this list."""
    work = requests * seconds
    options = [("always on", 2 * 730 * prices["hour"])]
    if wait >= 10:
        options.insert(0, ("serverless", work * prices["second"]))
    if wait >= 86_400:
        options.insert(0, ("batch", work / 3600 * prices["hour"]))
    return min(options, key=lambda o: o[1])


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
        if not data:
            raise ValueError("which data was it trained on?")
        self.versions.append({"metrics": dict(metrics), "data": data, "author": author,
                              "approved_by": None})
        return len(self.versions)

    def approve(self, number, by, slack=0.0):
        """PermissionError if `by` is the author. ValueError if one of the champion's metrics is
        missing, or is lower than the champion's by more than `slack`."""
        version = self.versions[number - 1]
        if by == version["author"]:
            raise PermissionError("someone else must approve")
        if self.champion:
            for name, value in self.versions[self.champion - 1]["metrics"].items():
                if version["metrics"].get(name, float("-inf")) < value - slack:
                    raise ValueError(f"{name} got worse")
        version["approved_by"] = by

    def promote(self, number):
        """Make an approved version the champion. PermissionError if it is not approved."""
        if not self.versions[number - 1]["approved_by"]:
            raise PermissionError("not approved")
        if number != self.champion:
            self.history.append(number)

    def rollback(self):
        """Go back to the previous champion and return it. ValueError if there is none."""
        if len(self.history) < 2:
            raise ValueError("no previous champion")
        self.history.pop()
        return self.champion
