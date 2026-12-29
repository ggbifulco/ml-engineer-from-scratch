[ML Engineer from scratch](../../../README.md) / [Data, from the database to streaming](../README.md)

# Real-time data: Kafka and feature stores

A stolen card is used six times in half an hour, and last night's data do not know. You build an event log, counts over the last few minutes, the handling of late events and a feature store.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/25-streaming-features/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/streaming-features)

## Why you need it

It is 11:08. Someone has stolen a credit card and is using it: 55 euros, then 13, then 48, then 46. Four payments in seven minutes.

The fraud model looks at every payment. Taken by itself, 48 euros is a perfectly normal amount. What gives the thief away is the **rhythm**: that card usually makes one purchase every two or three days. The model, though, uses features computed last night, and to the question "how many payments recently?" it answers zero. It will notice tomorrow.

The lessons on SQL and Spark work in **batches**: you collect a day of data, then process them all together. For many problems that is fine. For a fraud in progress you need **streaming** instead: every event is processed as soon as it arrives.

In this lesson you build the pieces you need:

- a log of events like that of **Kafka**, the most widely used system for moving them;
- a counter of the last ten minutes that does not go wrong after a crash;
- a rule for events that arrive late;
- a **feature store**, which gives the same features to training and to the app.

And you measure what it is worth: with the same number of blocked payments, the frauds found go from 2% to 79%.

## How it works

### A register you only write at the end of

An **event** is a fact that happened at a certain moment: "card 1249 paid 13.71 euros at 11:10". Kafka keeps it in a **topic**, a kind of diary: you add at the end and never erase what is written above, at least until the retention time you chose runs out.

Whoever writes is called a **producer**, whoever reads a **consumer**. To handle a lot of traffic the topic is divided into **partitions**, each on a machine. The position of an event in its partition is the **offset**.

![A topic with three partitions](figures/topic.en.svg)

*Ada's payments always end up in partition 0, one after the other.*

Who chooses the partition? The **key** of the event, with the same idea as Spark's shuffle:

$$
\text{partition} = \text{hash}(\text{key}) \bmod P
$$

$P$ is the number of partitions and $\bmod$ the remainder of the division. Same key, same partition, so **the payments of one card stay in order**. Between different partitions, instead, the order is not guaranteed.

### The bookmark

When a consumer reads an event, the event stays where it is. The consumer only remembers how far it has got, as with a bookmark.

![Two programs read the same topic](figures/readers.en.svg)

*The fraud model is almost up to date, tonight's report is behind. They do not disturb each other.*

That is why companies like Kafka: the payment system writes once, and ten different teams read when they want. If an eleventh arrives tomorrow, it can start again from the beginning.

### Counted twice

The bookmark is written **after** doing the work. If the program crashes right in between, on restart it reads again an event it has already counted.

![A crash between the count and the offset](figures/crash.en.svg)

*Writing the bookmark before the work would do the opposite: the event would be lost.*

This guarantee is called **at least once**: nothing is lost, something may repeat. The remedy is to make the work **idempotent**, that is, such that repeating it does not change the result. All it takes is a unique code for each event and a memory of those already seen.

### The last ten minutes

The feature we need is a count over a **sliding window**:

$$
c(t) = \text{number of events with time } t_i \text{ such that } t - 600 < t_i \le t
$$

At every new event you add it and remove those older than 600 seconds.

![The window slides forward](figures/windowed.en.svg)

*At second 650 the payment of second 0 has left the window.*

There is no need to count everything again: each event enters once and leaves once. So the work per event stays minimal even with millions of cards.

### When it happened and when it arrived

A customer pays by phone in a tunnel. The payment happens at minute 2, but reaches our systems at minute 14. Which window should it be counted in?

![Events that happened earlier and arrived later](figures/late.en.svg)

*The two red dots belong to the first window, but arrive when it should already be closed.*

Usually what matters is when it **happened** (*event time*), not when it arrived (*processing time*). But then when can a window be closed, if someone is still in the tunnel? You decide how long to wait, $d$, and compute the **watermark**:

$$
W = \max_i(t_i) - d
$$

It is the time of the most recent event seen so far, minus the wait. When $W$ passes the end of a window, that window closes. Whoever arrives later is left out. Waiting longer means losing fewer events and getting the result later: there is no choice that is right for everybody.

### One definition, two copies

You have a count that is up to date to the second. Now you need two opposite things:

- **training** wants millions of rows, each with the value the feature had **at that moment**;
- the **app** wants a single value, the last one, in a few milliseconds.

![The feature store writes in two places](figures/store.en.svg)

*If there is only one definition, the two values cannot diverge.*

A **feature store** does this: it computes once and writes to two archives. The **offline** one keeps the whole history, the **online** one only the last value, in a very fast database such as **Redis**.

For training the right operation is a **point-in-time join**: each payment is paired with the last value known **before** it, never a later one. It is the cutoff of the SQL lesson, with a different cut for every row.

### Keeping up

If $\lambda$ events per second arrive and you can process $\mu$ of them, the backlog grows at speed $\lambda - \mu$:

$$
\text{backlog after } t \text{ seconds} = (\lambda - \mu) \cdot t
$$

$\lambda$ (lambda) and $\mu$ (mu) are just the traditional names for arrivals and capacity. The backlog is called **lag**, and it is the first thing to watch: with a lag of ten minutes, "the last ten minutes" are already gone.

To work in parallel, consumers form a **group**, and each partition is given to only one of them. So:

$$
\text{consumers at work} = \min(\text{consumers}, \text{partitions})
$$

With 4 partitions, the eighth consumer just watches.

## Build it

### Step 1: a topic

`crc32` turns a text into a number, always the same one. The remainder of the division by 3 gives the partition.

```python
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
```
```text
ada      12 -> partition 0, offset 0
bruno    80 -> partition 0, offset 1
ada      15 -> partition 0, offset 2
carla     7 -> partition 1, offset 0
ada     900 -> partition 0, offset 3
bruno     9 -> partition 0, offset 4
Ada, in order: [12, 15, 900]
```

Ada and Bruno happen to be in the same partition, Carla in another. Ada's three payments are read back in the right order: 12, 15, 900.

`read` takes nothing away. Anyone can read again from any offset.

### Step 2: a crash at the worst moment

The consumer adds up each customer's spending. We bring it down after the third event, counted but not yet noted, then start another one that resumes from the last offset written.

```python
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
```
```text
crashed before writing the offset -> {'ada': 27, 'bruno': 80}
finished -> {'ada': 942, 'bruno': 89}
now with the event ids
crashed before writing the offset -> {'ada': 27, 'bruno': 80}
finished -> {'ada': 927, 'bruno': 89}
```

In the first case Ada appears to have spent 942 euros instead of 927: the 15 euros were counted twice. With the list of events already seen the total is right again.

Here `seen` is in memory and survives because the crash is pretend. In a real system the total and the last event counted are saved **together**, in the same database operation.

### Step 3: the sliding window

`deque` is a list from which the first element can be removed quickly.

```python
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
```
```text
second     0: (count, total) = (1, 20.0)
second   200: (count, total) = (2, 35.0)
second   500: (count, total) = (3, 65.0)
second   650: (count, total) = (3, 55.0)
second  1200: (count, total) = (2, 50.0)
```

At second 650 a payment of 10 comes in and one of 20 goes out: the count stays at 3, the total drops to 55. At 1,200 only the last two are left.

The total is updated with one addition and one subtraction, without going over all the events again. In production you need a window for each card.

### Step 4: those who arrive late

Ten events, with the minute they happened and the minute they arrived. We count how many there are in each ten-minute window, in three ways.

```python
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
```
```text
true counts:            {0: 6, 10: 3, 20: 1}
by arrival time:        {0: 4, 10: 5, 20: 1}, lost 0, first window ready at minute 11
by event time, no wait: {0: 5, 10: 3, 20: 1}, lost 1, first window ready at minute 12
by event time, wait 5:  {0: 6, 10: 3, 20: 1}, lost 0, first window ready at minute 18
```

- **By arrival time**: 4 instead of 6 in the first window. Two payments ended up in the wrong one, and nobody notices.
- **By event time, without waiting**: the window closes at minute 12 and one event is left out.
- **Waiting 5 minutes**: the figures add up, but the result is ready at minute 18.

For a report 6 more minutes do not matter at all. To block a fraud they are too many, and in fact there people prefer an immediate count, perhaps incomplete, that is updated when the rest arrives.

### Step 5: two versions of the same feature

We create 30 days of payments for 4,000 cards. 3% of the cards are stolen and used 4 to 8 times in half an hour. For every payment we compute how many the same card had made: in the previous day, counted at midnight, or in the last ten minutes.

```python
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
```
```text
 card  hour  amount  fraud  last_day_at_midnight  last_10_min
 1249 11.13   55.34      1                     0            0
 1249 11.18   13.71      1                     0            1
 1249 11.20   48.85      1                     0            2
 1249 11.24   46.72      1                     0            3
 1249 11.29   30.00      1                     0            4
```

These are the payments of a stolen card. The midnight count always says zero, because at midnight nothing had happened yet. The real-time one climbs: 0, 1, 2, 3, 4.

`searchsorted` finds the position of a value in a sorted list. The difference between two positions is the number of events in between.

### Step 6: what freshness is worth

Three identical models, with different features. We train on the first 20 days and test on the last 10. The fraud office can block 2% of the payments: how many frauds are among them?

```python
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
```
```text
amount only        frauds found by blocking 2% of the payments: 2%
+ nightly count    frauds found by blocking 2% of the payments: 2%
+ last 10 minutes  frauds found by blocking 2% of the payments: 79%
```

![Frauds found with different features](figures/fresh.en.svg)

*Same model, same number of blocked payments.*

The amount alone says nothing: by blocking 2% at random you would find about 2% of the frauds. The nightly count adds nothing. The one of the last ten minutes takes it to 79%. The rest is hard to catch, because a thief's **first** payment looks like all the others.

This is the question to ask before building a real-time system: **how much does the decision improve if the data are fresh?** For fraud, enormously. For predicting who will cancel a subscription next month, hardly at all.

### Step 7: a small feature store

pandas' `merge_asof` is the point-in-time join: for each question, the last value before or at that moment.

```python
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
```
```text
online, minute 10: 3
online, minute 40: None
 card  t  value
    7  4      1
    7  8      2
    8  8      1
```

For card 7 at minute 4 the value is 1, at minute 8 it is 2. The 3, which arrived at minute 9, does not appear, and rightly so: at that moment it did not exist yet.

Look at the second line. At minute 40 the last value is 31 minutes old, and the store answers `None` instead of 3. An expired value is worse than a missing one, because it looks good. In the lesson on training-serving skew you will see what happens when the two copies do not match.

### Step 8: a traffic peak

One consumer processes 500 events per second. 800 arrive, but during the sale, from minute 10 to 30, they become 3,000.

```python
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
```
```text
2 consumers, 4 partitions: at worst 2,400,000 waiting, 40.0 minutes late, clear at minute None
4 consumers, 4 partitions: at worst 1,200,000 waiting, 10.0 minutes late, clear at minute 46
8 consumers, 4 partitions: at worst 1,200,000 waiting, 10.0 minutes late, clear at minute 46
8 consumers, 8 partitions: at worst         0 waiting,  0.0 minutes late, clear at minute 30
```

![The backlog during a peak](figures/lag.en.svg)

*With 2 consumers the backlog is not cleared even in an hour.*

With 4 consumers you get to ten minutes of delay, and catch up only at minute 46. Doubling them without changing the partitions does not move a single number: the third line is identical to the second. With 8 partitions the peak goes unnoticed.

So it pays to have plenty of partitions from the start. You can add some later, but that changes the remainder of the division, and a card's new events end up in a different partition from the old ones.

Run it: `python learn.py run 25`.

## In production

### A real consumer

With `confluent-kafka`, one of the most used Python libraries. You recognise everything: the key, the offset, the order of the operations.

```python
import json
from confluent_kafka import Consumer

consumer = Consumer({
    "bootstrap.servers": "localhost:9092",
    "group.id": "fraud-features",                          # consumers with this name share the work
    "auto.offset.reset": "earliest",                       # first time ever: start from the beginning
    "enable.auto.commit": False,                           # we decide when the work is done
})
consumer.subscribe(["payments"])
try:
    while True:
        message = consumer.poll(timeout=1.0)
        if message is None:
            continue
        if message.error():
            raise RuntimeError(message.error())
        event = json.loads(message.value())
        update_features(event["id"], event["card"], event["time"], event["amount"])  # idempotent
        consumer.commit(message=message, asynchronous=False)                         # then this
finally:
    consumer.close()
```

Writing the offset after **every** event is safe but slow. Usually it is done every few hundred: after a crash a few more are read again, and the work is idempotent anyway.

To try Kafka on your computer a container is enough; the quick start on the official site gives the command.

### Windows without writing them by hand

For windows, delays and crashes there are dedicated tools. If you already have Spark, its streaming version uses almost the same code as last lesson:

```python
payments = (spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "localhost:9092").option("subscribe", "payments").load()
    .select(F.from_json(F.col("value").cast("string"),
                        "card long, time timestamp, amount double").alias("e")).select("e.*"))

counts = (payments
    .withWatermark("time", "5 minutes")                                    # how long to wait
    .groupBy(F.window("time", "10 minutes", "1 minute"), "card")           # sliding by one minute
    .agg(F.count("*").alias("n"), F.sum("amount").alias("total")))
```

**Flink** is the most common alternative when you need answers in less than a second.

### A real feature store

**Feast** is open source. You describe the features once, then ask for them in two ways:

```python
FEATURES = ["card_activity:payments_10m", "card_activity:total_10m"]

# training: for every payment, the value known at that moment
training = store.get_historical_features(entity_df=payments, features=FEATURES).to_df()

# app: the last value, in milliseconds
row = store.get_online_features(features=FEATURES, entity_rows=[{"card": 1249}]).to_dict()

# the streaming job writes here, in both archives at once
store.push("card_activity_source", new_values, to=PushMode.ONLINE_AND_OFFLINE)
```

In the definition of each group of features there is a `ttl` (*time to live*), the maximum age: it is our `max_age`. Databricks, SageMaker and Vertex AI have their own feature stores, with the same two halves.

### Do you need real time?

| How fresh it must be | Examples | Solution |
|---|---|---|
| One day | Cancellations, sales forecasts | An SQL query every night |
| One hour | Stock, prices | The same query, more often |
| Computable from the request itself | Time of day, amount, difference from the usual | No streaming: it is computed in the app |
| A few seconds | Fraud, what the user is looking at right now | Streaming |

A real-time system must be watched day and night, and costs much more than a nightly query. Start from batch, measure how much the model would improve with fresher data, as in step 6, and only then decide. A feature store, too, makes sense when several models use the same features: for a single model a table and a little discipline are enough.

## Where it breaks

**Events without a key.** Kafka hands them out as it likes and the order is lost: you might read "refunded" before "paid". Use as the key the thing whose order you want to keep.

**A key that is too popular.** If half of the events come from a single shop and the key is the shop, one partition bursts and the others sleep. It is the same skew as in Spark.

**Trusting "exactly once".** Kafka guarantees it when reading and writing inside Kafka. If you write to another database or send an email, handling duplicates is up to you.

**Counting the current event too.** In training the count includes the payment under examination, in the app it does not, because it has not arrived yet. One number of difference, and the model gets it wrong. Decide once and write it in the definition.

**Training with features that are too fresh.** If in production the count arrives 30 seconds late, training must use values that are 30 seconds old. Otherwise it learns from information it will not have.

**No alarm on the lag.** The system works, answers, gives no errors, and meanwhile it is working on data from an hour ago. Check the age of the last event processed, not only whether the program is on.

## Key terms

| Term | What it means |
|---|---|
| Batch, streaming | Processing everything together now and then, or one event at a time as it arrives |
| Topic | A log of events, written only at the end |
| Producer, consumer | Who writes the events and who reads them |
| Offset | The position of an event in its partition |
| At least once | Nothing is lost, something may repeat |
| Sliding window | The events of the last N minutes, continuously updated |
| Event time | The moment an event happened |
| Watermark | The moment beyond which you stop waiting for latecomers |
| Lag | Events that have arrived and are not processed yet |
| Feature store | An archive of features with one definition and two copies |
| Point-in-time join | Pairing each row with the value known at that moment |
| TTL | The maximum age beyond which a value is no longer valid |

## Exercise: Counting the last few minutes without mistakes

Events arrive repeated, out of order and sometimes too late. Write the class that keeps the counts for a fraud model.

- **`add`** records an event. A duplicate is not counted and an event beyond the allowed delay is refused. *Hint: check duplicates first and the delay afterwards. The clock, `newest`, can only move forward.*
- **`value`** gives the number and the total of the events in the last `size` seconds. *Hint: events may arrive out of order, so removing the first ones in the list is not enough.*
- **`forget`** frees the memory. *Hint: `now` may be behind by `lateness`, so an event is needed as long as it is more recent than `newest - lateness - size`. And an id already seen can be forgotten only when a duplicate of it would be refused anyway.*

Without `forget` the program works beautifully for a week, then runs out of memory.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 25
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** 1,200 events per second arrive and you process 1,000. How many are waiting after an hour? If arrivals then drop to 700, how long does it take to catch up? *Hint: first the growth per second, then the clearing per second.*
2. **How long to wait.** Add to `arrivals` twenty events with random delays and plot, for waits from 0 to 15 minutes, the events lost and the minute at which the first window is ready. *Hint: `rng.exponential(3)` gives many short delays and a few long ones.*
3. **A different window.** Repeat steps 5 and 6 with windows of 2, 30 and 120 minutes. Which one finds the most frauds? Why does a very long window stop helping? *Hint: just change the last parameter of `add_counts`.*
4. **Real Kafka.** Start Kafka in a container, write a producer that sends the payments of step 5 and a consumer that updates the counts. Stop it halfway and restart it: the totals must be right. *Hint: use the card as the key and a unique `id` in every event.*

**Done when** you can interrupt the consumer at any moment, restart it and get the same counts, and you can say how many seconds old the oldest value the app may receive is.

## Check your understanding

**1. In Kafka, when are you sure that two events are read in the order they arrived?**

- **A.** Always
- **B.** When they are in the same partition, for example because they have the same key
- **C.** When they are from the same day

<details>
<summary>Answer</summary>

**B.** The order holds inside a partition. With the card number as the key, the payments of one card stay in order.

</details>

**2. A program counts an event, then crashes before writing the offset. What happens on restart?**

- **A.** The event is lost
- **B.** The event is read and counted again
- **C.** Kafka notices and skips it

<details>
<summary>Answer</summary>

**B.** It restarts from the last offset written. That is why the count must recognise events already seen.

</details>

**3. What is a watermark?**

- **A.** The maximum number of events per second
- **B.** A signature that protects the data
- **C.** The moment beyond which you stop waiting for late events

<details>
<summary>Answer</summary>

**C.** The longer you wait, the fewer events you lose, but the later the result arrives. It is a trade-off to choose.

</details>

**4. A topic has 4 partitions and the consumers of your group are falling behind. You go from 4 to 8 consumers. What changes?**

- **A.** The delay halves
- **B.** Nothing: four of them have no work
- **C.** Events are counted twice

<details>
<summary>Answer</summary>

**B.** In a group each partition has a single reader. To go faster you need more partitions.

</details>

**5. Why does a feature store keep two copies of the features?**

- **A.** To have a backup
- **B.** Because training wants the history and the app wants the last value in a few milliseconds
- **C.** Because one is for tests and the other for production

<details>
<summary>Answer</summary>

**B.** They are two opposite needs. The definition, though, is a single one, so the values match.

</details>

## Go deeper

- [Kafka: Introduction](https://kafka.apache.org/42/getting-started/introduction/)
- [Flink: event time e watermark](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/)
- [Feast: Quickstart](https://docs.feast.dev/getting-started/quickstart)

---

[← 24. Big data: Spark and Databricks](../24-spark-databricks/README.md) &nbsp;·&nbsp; [26. Your first complete neural network →](../../05-deep-learning-basics/26-neural-network/README.md)
