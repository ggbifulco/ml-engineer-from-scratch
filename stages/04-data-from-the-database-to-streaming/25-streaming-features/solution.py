"""Counting the last few minutes without mistakes: reference solution"""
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
        self.ids = {}

    def add(self, event_id, key, time, amount):
        """Record an event. Return False, without counting it, if it is a repeat of an event already
        counted; return False and add 1 to `refused` if it is too late. Otherwise return True."""
        if event_id in self.ids:
            return False
        if time < self.newest - self.lateness:
            self.refused += 1
            return False
        self.newest = max(self.newest, time)
        self.ids[event_id] = time
        self.events.setdefault(key, []).append((time, amount))
        return True

    def value(self, key, now):
        """(count, total) of the events of `key` with now - size < time <= now.
        `now` may be earlier than the newest event, but not by more than `lateness`."""
        inside = [a for t, a in self.events.get(key, []) if now - self.size < t <= now]
        return len(inside), sum(inside)

    def forget(self):
        """Drop everything that can no longer matter: events that no allowed `now` can still see, and
        ids so old that a repeat would be refused anyway. Return how many events remain in memory."""
        limit = self.newest - self.lateness
        for key in list(self.events):
            kept = [e for e in self.events[key] if e[0] > limit - self.size]
            if kept:
                self.events[key] = kept
            else:
                del self.events[key]
        self.ids = {i: t for i, t in self.ids.items() if t >= limit}
        return sum(map(len, self.events.values()))
