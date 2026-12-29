"""Big data: Spark and Databricks

When the data no longer fit in one computer, the work is split among many. You build miniature partitions, a shuffle, lazy queries and a table with versions: the ideas behind Spark, Databricks and Delta Lake.
https://futureintelligence.space/academy/paths/ml-engineer/spark-databricks
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(0)
N = 1_000_000                                               # views of an online shop
events = pd.DataFrame({
    "product": rng.zipf(1.6, N) % 20_000,                   # few products get most of the views
    "country": rng.choice(["IT", "FR", "DE", "ES"], N, p=[.55, .2, .15, .1]),
    "seconds": rng.gamma(2, 15, N).round(1)})

def split(table, n):                                        # n pieces, as if on n machines
    return [table.iloc[i::n] for i in range(n)]

parts = split(events, 8)
print("rows in each partition:", [len(p) for p in parts])
partial = [p.groupby("country")["seconds"].sum() for p in parts]        # each on its own
total = pd.concat(partial).groupby(level=0).sum()                       # then together
print(total.round(0).to_dict())
print("same as on one machine:",
      np.allclose(total, events.groupby("country")["seconds"].sum()))

uneven = [events[events["country"] == "IT"].head(300_000), events[events["seconds"] > 60]]
true = pd.concat(uneven)["seconds"].mean()
of_means = np.mean([p["seconds"].mean() for p in uneven])
sums = [(p["seconds"].sum(), len(p)) for p in uneven]       # two numbers per partition
combined = sum(s for s, n in sums) / sum(n for s, n in sums)
print(f"true mean {true:.2f}   mean of the means {of_means:.2f}   sums and counts {combined:.2f}")

def shuffle(parts, key, n=8):
    """Sends every row to the machine chosen by its key. Returns the new partitions
    and how many rows had to travel."""
    inbox, moved = [[] for _ in range(n)], 0
    for here, p in enumerate(parts):
        for there, rows in p.groupby(p[key] % n):
            inbox[there].append(rows)
            moved += len(rows) if there != here else 0
    return [pd.concat(rows) for rows in inbox], moved

def views(p): return p.groupby("product", as_index=False)["views"].sum()

ones = [p.assign(views=1)[["product", "views"]] for p in parts]
direct, moved_direct = shuffle(ones, "product")
small = [views(p) for p in ones]                            # count at home before leaving
combined, moved_small = shuffle(small, "product")
a = pd.concat(views(p) for p in direct).sort_values("product")
b = pd.concat(views(p) for p in combined).sort_values("product")
print(f"rows moved, sending everything: {moved_direct:,}")
print(f"rows moved, counting first:     {moved_small:,}   same result: {np.array_equal(a, b)}")

class Lazy:
    """A table that only writes down what to do. The work starts with collect()."""
    def __init__(self, source, steps=()):
        self.source, self.steps = source, steps
    def add(self, *step): return Lazy(self.source, self.steps + (step,))
    def select(self, *columns): return self.add("select", columns)
    def where(self, column, value): return self.add("where", (column, value))

    def collect(self, optimise=True):
        table, read = self.source, self.source.size
        filters = [v for kind, v in self.steps if kind == "where"]
        columns = [v for kind, v in self.steps if kind == "select"][-1]
        if optimise:                                        # read only what will be used
            needed = {*columns, *(c for c, v in filters)}
            read = len(needed) * len(table)
        for column, value in filters:
            table = table[table[column] == value]
        return table[list(columns)], read

query = Lazy(events).where("country", "IT").select("seconds")
print("after writing the query, steps noted:", len(query.steps), "  rows read: 0")
for optimise in (False, True):
    result, read = query.collect(optimise)
    print(f"optimise={optimise!s:5}  cells read {read:,}  rows in the result {len(result):,}")

products = pd.DataFrame({"product": np.arange(20_000), "price": rng.gamma(3, 10, 20_000).round(2)})
products = products.sample(frac=1, random_state=0)          # in no particular order
views_table = [p[["product", "seconds"]] for p in parts]

_, moved_events = shuffle(views_table, "product")
_, moved_products = shuffle(split(products, 8), "product")
print(f"shuffle join:   {moved_events + moved_products:>9,} rows travel")
print(f"broadcast join: {len(products) * 7:>9,} rows travel")      # a copy to the other 7
joined = [p.merge(products, on="product") for p in views_table]    # each at home, no trips
print("rows joined:", sum(map(len, joined)))

def times(parts, rows_per_second=20_000):                   # the slowest machine decides
    work = [len(p) / rows_per_second for p in parts]
    return max(work), sum(work) / len(work)

crowd, _ = shuffle(ones, "product")
print("rows per machine:", [len(p) for p in crowd])
slowest, average = times(crowd)
print(f"finished after {slowest:.0f} s, but the average machine worked {average:.0f} s")

salted = [p.assign(salt=rng.integers(0, 8, len(p))) for p in ones]
salted = [p.assign(place=(p["product"] + p["salt"]) % 8) for p in salted]
even, _ = shuffle(salted, "place")
print("with salt:       ", [len(p) for p in even])
print(f"finished after {times(even)[0]:.0f} s")
again = [p.groupby(["product", "salt"], as_index=False)["views"].sum() for p in even]
again = views(pd.concat(again))                             # a second, tiny, final sum
print("same result:", np.array_equal(again, a))

import json, pathlib, tempfile

class DeltaTable:
    """Files that never change, plus a log that says which ones are valid."""
    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
    def _log(self): return sorted(self.folder.glob("*.json"))
    def commit(self, table=None, remove=()):
        version, entry = len(self._log()), {"remove": list(remove), "add": []}
        if table is not None:
            name = f"part-{version}.csv"
            table.to_csv(self.folder / name, index=False)   # first the data...
            entry["add"] = [name]
        (self.folder / f"{version:05d}.json").write_text(json.dumps(entry))   # ...then the log
    def files(self, version=None):
        valid = []
        last = len(self._log()) if version is None else version + 1
        for file in self._log()[:last]:
            entry = json.loads(file.read_text())
            valid = [f for f in valid if f not in entry["remove"]] + entry["add"]
        return valid
    def read(self, version=None):
        return pd.concat(pd.read_csv(self.folder / f) for f in self.files(version))

table = DeltaTable(tempfile.mkdtemp())
table.commit(pd.DataFrame({"day": ["Mon"] * 3, "amount": [10, 20, 30]}))              # version 0
table.commit(pd.DataFrame({"day": ["Tue"] * 2, "amount": [1000, 2000]}))              # version 1
table.commit(pd.DataFrame({"day": ["Tue"] * 2, "amount": [10, 20]}), ["part-1.csv"])  # version 2
(table.folder / "part-3.csv").write_text("day,amount\nWed,5")        # a job that died halfway
print("today:", table.files(), " total", table.read()["amount"].sum())
print("version 1:", table.files(1), " total", table.read(version=1)["amount"].sum())
