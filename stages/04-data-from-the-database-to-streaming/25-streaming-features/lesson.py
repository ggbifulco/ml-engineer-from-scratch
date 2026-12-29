"""Real-time data: Kafka and feature stores

A stolen card is used six times in half an hour, and last night's data do not know. You build an event log, counts over the last few minutes, the handling of late events and a feature store.
https://futureintelligence.space/academy/paths/ml-engineer/streaming-features
"""
import json, zlib
import numpy as np, pandas as pd

class Topic:
    """A log divided into partitions: events are only added at the end, never changed."""
    def __init__(self, n_partitions):
        self.partitions = [[] for _ in range(n_partitions)]
    def send(self, key, value):
        p = zlib.crc32(key.encode()) % len(self.partitions)            # same key, same partition
        self.partitions[p].append((key, value))
        return p, len(self.partitions[p]) - 1                          # partition and offset
    def read(self, partition, offset, limit=100):
        return self.partitions[partition][offset:offset + limit]

payments = Topic(3)
for key, value in [("ada", 12), ("bruno", 80), ("ada", 15), ("carla", 7), ("ada", 900),
                   ("bruno", 9)]:
    p, offset = payments.send(key, value)
    print(f"{key:6} {value:4} -> partition {p}, offset {offset}")
print("Ada, in order:", [v for k, v in payments.read(0, 0) if k == "ada"])

class Consumer:
    def __init__(self, topic, offsets):
        self.topic, self.offsets = topic, offsets                      # offsets survive a crash
    def run(self, partition, handle, crash_after=None):
        start = self.offsets.get(partition, 0)
        for i, (key, value) in enumerate(self.topic.read(partition, start)):
            handle((partition, start + i), key, value)
            if crash_after == i + 1:
                return "crashed before writing the offset"
            self.offsets[partition] = start + i + 1                    # commit: done up to here
        return "finished"

def total(careful):
    spent, seen = {}, set()
    def handle(event_id, key, value):
        if careful and event_id in seen:
            return                                                     # already counted: skip
        seen.add(event_id)
        spent[key] = spent.get(key, 0) + value
    offsets = {}
    print(Consumer(payments, offsets).run(0, handle, crash_after=3), "->", spent)
    print(Consumer(payments, offsets).run(0, handle), "->", spent)

total(careful=False)
print("now with the event ids")
total(careful=True)

from collections import deque

class SlidingWindow:
    """How many events, and for how much money, in the last `seconds`."""
    def __init__(self, seconds):
        self.seconds, self.events, self.total = seconds, deque(), 0.0
    def add(self, t, amount):
        self.events.append((t, amount))
        self.total += amount
        while self.events[0][0] <= t - self.seconds:                   # too old: out
            self.total -= self.events.popleft()[1]
        return len(self.events), round(self.total, 2)

window = SlidingWindow(600)
for t, amount in [(0, 20), (200, 15), (500, 30), (650, 10), (1200, 40)]:
    print(f"second {t:5}: (count, total) = {window.add(t, amount)}")

# (when it happened, when it reached us), in minutes. One phone was in a tunnel.
arrivals = [(1, 1), (3, 3), (6, 7), (8, 8), (4, 11), (12, 12), (2, 14), (13, 15), (17, 18),
            (21, 21)]

def counts(by, wait=0):
    """Events in each 10-minute window. A window closes when the watermark passes its end."""
    windows, closed, lost, watermark, ready = {}, {}, 0, -1, {}
    for happened, arrived in arrivals:
        start = (happened if by == "event" else arrived) // 10 * 10
        if start in closed:
            lost += 1                                                  # its window is gone
        else:
            windows[start] = windows.get(start, 0) + 1
        watermark = max(watermark, (happened if by == "event" else arrived) - wait)
        for s in [s for s in windows if s + 10 <= watermark]:
            closed[s], ready[s] = windows.pop(s), arrived
    return f"{ {**closed, **windows} }, lost {lost}, first window ready at minute {ready[0]}"

print("true counts:           ", {0: 6, 10: 3, 20: 1})
print("by arrival time:       ", counts("arrival"))
print("by event time, no wait:", counts("event"))
print("by event time, wait 5: ", counts("event", 5))

rng = np.random.default_rng(1)
rows = []
for card in range(4000):                                               # 30 days of payments
    t = np.sort(rng.uniform(0, 30 * 24, rng.poisson(12)))
    rows += [(card, x, a, 0) for x, a in zip(t, rng.gamma(2, 20, len(t)))]
    if rng.random() < .03:                                             # stolen: many, quickly
        start, k = rng.uniform(0, 30 * 24 - 1), rng.integers(4, 9)
        burst = start + np.sort(rng.uniform(0, .5, k))
        rows += [(card, x, a, 1) for x, a in zip(burst, rng.gamma(2, 24, k))]
data = pd.DataFrame(rows, columns=["card", "hour", "amount", "fraud"])
data = data.sort_values("hour", ignore_index=True)

def add_counts(d, name, clock, hours):
    """Payments of the same card in the `hours` before clock(hour), the current one excluded."""
    out = np.zeros(len(d), int)
    for _, g in d.groupby("card"):
        t = g["hour"].to_numpy()
        until = np.minimum(clock(t), t)
        out[g.index] = np.searchsorted(t, until, "left") - np.searchsorted(t, until - hours, "left")
    d[name] = out

add_counts(data, "last_day_at_midnight", lambda t: t // 24 * 24, 24)   # computed every night
add_counts(data, "last_10_min", lambda t: t, 1 / 6)                    # computed on the stream
print(data[data["fraud"] == 1].head(5).round(2).to_string(index=False))

from sklearn.ensemble import HistGradientBoostingClassifier

past, recent = data[data["hour"] < 480], data[data["hour"] >= 480]
sets = {"amount only": ["amount"],
        "+ nightly count": ["amount", "last_day_at_midnight"],
        "+ last 10 minutes": ["amount", "last_10_min"]}
for name, columns in sets.items():
    model = HistGradientBoostingClassifier(max_iter=60, random_state=0)
    p = model.fit(past[columns], past["fraud"]).predict_proba(recent[columns])[:, 1]
    top = np.argsort(-p, kind="stable")[:len(recent) // 50]            # we can block 2%
    found = recent["fraud"].to_numpy()[top].sum() / recent["fraud"].sum()
    print(f"{name:18} frauds found by blocking 2% of the payments: {found:.0%}")

class FeatureStore:
    """One definition, two copies: all the history for training, the last value for the app."""
    def __init__(self): self.history, self.latest = [], {}
    def push(self, card, t, value):
        self.history.append((card, t, value))
        if card not in self.latest or t >= self.latest[card][0]:
            self.latest[card] = (t, value)
    def online(self, card, now, max_age):
        t, value = self.latest.get(card, (-np.inf, None))
        return value if now - t <= max_age else None                   # too old: say so
    def offline(self, questions):                                      # the value of that moment
        h = pd.DataFrame(self.history, columns=["card", "t", "value"]).sort_values("t")
        return pd.merge_asof(questions.sort_values("t"), h, on="t", by="card")

store = FeatureStore()
for card, t, value in [(7, 1, 1), (7, 5, 2), (8, 6, 1), (7, 9, 3)]:
    store.push(card, t, value)
print("online, minute 10:", store.online(7, now=10, max_age=5))
print("online, minute 40:", store.online(7, now=40, max_age=5))
print(store.offline(pd.DataFrame({"card": [7, 7, 8], "t": [4, 8, 8]})).to_string(index=False))

def lag(arriving, consumers, partitions, each=500, minutes=60):
    """Events waiting at the end of each minute. Rates are per second."""
    working, waiting, out = min(consumers, partitions), 0, []
    for m in range(minutes):
        waiting = max(0, waiting + (arriving(m) - working * each) * 60)
        out.append(waiting)
    return out

sale = lambda m: 3000 if 10 <= m < 30 else 800                         # a 20-minute rush
for consumers, partitions in ((2, 4), (4, 4), (8, 4), (8, 8)):
    w = lag(sale, consumers, partitions)
    late = max(w) / (min(consumers, partitions) * 500) / 60
    end = next((m for m in range(30, 60) if w[m] == 0), None)
    print(f"{consumers} consumers, {partitions} partitions: at worst {max(w):>9,} waiting, "
          f"{late:4.1f} minutes late, clear at minute {end}")
