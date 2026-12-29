"""Counting the last few minutes without mistakes

Instructions in README.md. Check your work with: python learn.py check 25
"""
from collections import deque  # noqa: F401  (you may find it useful)


class SlidingFeatures:
    """Count and total of the events of each key in the last `size` seconds.

    `lateness`: an event is refused if its time is more than `lateness` seconds before the largest
    time seen so far, over all keys.
    """

    def __init__(self, size, lateness):
        self.size, self.lateness = size, lateness
        self.newest = float("-inf")                 # largest event time seen
        self.refused = 0
        self.events = {}                            # key -> what you need to remember

    def add(self, event_id, key, time, amount):
        """Record an event. Return False, without counting it, if it is a repeat of an event already
        counted; return False and add 1 to `refused` if it is too late. Otherwise return True."""
        raise NotImplementedError("your turn")

    def value(self, key, now):
        """(count, total) of the events of `key` with now - size < time <= now.
        `now` may be earlier than the newest event, but not by more than `lateness`."""
        raise NotImplementedError("your turn")

    def forget(self):
        """Drop everything that can no longer matter: events that no allowed `now` can still see, and
        ids so old that a repeat would be refused anyway. Return how many events remain in memory."""
        raise NotImplementedError("your turn")
