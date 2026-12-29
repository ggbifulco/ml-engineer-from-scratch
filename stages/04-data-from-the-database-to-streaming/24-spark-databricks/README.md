[ML Engineer from scratch](../../../README.md) / [Data, from the database to streaming](../README.md)

# Big data: Spark and Databricks

When the data no longer fit in one computer, the work is split among many. You build miniature partitions, a shuffle, lazy queries and a table with versions: the ideas behind Spark, Databricks and Delta Lake.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/24-spark-databricks/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/spark-databricks)

## Why you need it

The query of the last lesson ran on 10,000 orders. Now the shop has grown and records every page view: two billion rows a month, 400 gigabytes. Your computer has 16 GB of memory. `pd.read_csv` crashes after a minute.

You can buy a bigger computer, and as long as that is enough it is the right choice. Sooner or later, though, it is not enough. The other way is to use many of them together.

Imagine having to count the votes of a city. One person alone would take weeks. So each polling station counts its own and reports a total, and one office adds up the totals. **Spark** works like this: it splits the table into pieces, hands them out to many machines and puts the results together. **Databricks** is the company, founded by the creators of Spark, that offers it ready to use on the cloud together with everything around it.

Spark and Databricks appear in many job ads for ML engineers. The code is easy to learn, because it resembles SQL and pandas. What is hard is understanding why the same code sometimes ends in two minutes and sometimes in three hours. In this lesson you build the mechanisms in Python, so you learn to recognise the culprits:

- the **shuffle**, that is, rows travelling between machines;
- a **key that is too popular**, which loads a single machine;
- a **join** done the wrong way.

## How it works

### One director and many workers

A group of machines working together is called a **cluster**. One of them, the **driver**, runs your program and organises the work. The others, the **executors**, carry it out.

![A driver and four executors](figures/cluster.en.svg)

*Each piece of the table is called a partition. A machine works on more than one at a time.*

A Spark table is called a **DataFrame**, as in pandas. The difference is that it is not in any one place: it is the set of its **partitions**, scattered over the cluster. The work on one partition is called a **task**.

### Ten machines are not ten times faster

Part of the work cannot be split: reading the list of files, adding up the totals, saving the result. If that part is a fraction $s$ of the time, with $n$ machines the gain is

$$
\text{times faster} = \frac{1}{s + \dfrac{1 - s}{n}}
$$

The first piece of the denominator never changes, the second is divided by $n$. With $s = 0.1$ and a great many machines the second one vanishes and $1 / 0.1 = 10$ is left: **never more than 10 times**, not even with a thousand machines. It is **Amdahl's law**.

![The gain flattens out](figures/speedup.en.svg)

*A mere 2% of work that cannot be split, and 64 machines are worth 28.*

### The shuffle, the expensive part

Some operations happen on the spot. To filter the Italian rows, each machine looks at its own and talks to nobody. They are called **narrow** operations.

Counting the views **per product** is different. The rows of product A are scattered everywhere, and somebody must have them all in front of them. So every row sets off for the machine chosen by its key, usually with the remainder of a division. This is the **shuffle**.

![Every key travels to its machine](figures/shuffle.en.svg)

*The network is much slower than memory. That is why the shuffle almost always dominates the total time.*

How many rows travel? With $n$ machines, a row is already in the right place once every $n$ times. The others leave:

$$
\text{rows moved} \approx N \cdot \frac{n - 1}{n}
$$

With 8 machines 7 rows out of 8 travel. Grouping, joining, sorting and removing duplicates all cause a shuffle.

### Laziness is a virtue

When you write `df.filter(...)`, Spark filters nothing. It **takes a note**. The work begins only when you ask for a result: showing some rows, counting them, saving them. The former are called **transformations**, the latter **actions**.

Waiting pays off, because Spark sees the whole request before starting and can rearrange it.

![Spark reads only the columns it needs](figures/lazy.en.svg)

*If in the end you need only one column, why read the others?*

It works well with the **Parquet** format, which stores data by columns: each column can be read by itself. In a CSV, to get to the third one you have to go through the first two.

### Two ways of joining

To join two large tables you shuffle both: rows with the same key meet on the same machine. If one of them is small, though, there is a shortcut: **copying it whole to every machine**. The large one does not move.

![Shuffle join and broadcast join](figures/broadcast.en.svg)

*The broadcast join sends around the small table instead of the large one.*

### One machine that never finishes

A distributed operation ends when the **slowest** machine ends:

$$
T = \max(t_1, t_2, \dots, t_n)
$$

If one key is much more frequent than the others, its machine receives a mountain of rows. This is called **skew** (in the lesson on training-serving skew the same word will mean something else).

![Rows per machine with and without salt](figures/skew.en.svg)

*The product on offer has almost half of the views, and they all go to the second machine.*

One remedy is **salt**: you add to the key a random number from 0 to 7, so product A becomes A-0, A-1, …, A-7 and spreads over eight machines. Then you add up the eight partial results.

### A table with versions

The data sit in files on shared storage, such as S3. Files alone have a problem: if a job stops while writing, half-written data are left behind and readers do not know.

**Delta Lake** adds a **log**: a register saying which files are part of the table. First the data are written, then, in a single operation, the line in the log. Until that line is there, for readers those files do not exist.

![Which files are valid in each version](figures/log.en.svg)

*Old files are not changed. That is why you can go back to an earlier version.*

For machine learning this is very useful: you can note "trained on version 42" and find those exact data again, as long as the old files have not been deleted.

## Build it

We build the mechanisms with pandas, pretending that each piece of the table is on a different machine.

### Step 1: splitting and putting back together

One million views, in eight partitions. Each "machine" adds up the seconds per country, then the sums are added up.

```python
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
```
```text
rows in each partition: [125000, 125000, 125000, 125000, 125000, 125000, 125000, 125000]
{'DE': 4500068.0, 'ES': 2988468.0, 'FR': 5994626.0, 'IT': 16529325.0}
same as on one machine: True
```

`iloc[i::n]` takes one row every `n`, starting from the `i`-th. The result is identical to that of a single machine, because a sum of sums is the sum of everything.

Notice how little travels: each machine sends out **four numbers**, one per country, not 125,000 rows.

### Step 2: averages do not split that way

With sums, counts, minimums and maximums the trick always works. With averages it does not. Take two partitions that differ from each other: one with 300,000 Italian views, the other with only the long views.

```python
uneven = [events[events["country"] == "IT"].head(300_000), events[events["seconds"] > 60]]
true = pd.concat(uneven)["seconds"].mean()
of_means = np.mean([p["seconds"].mean() for p in uneven])
sums = [(p["seconds"].sum(), len(p)) for p in uneven]       # two numbers per partition
combined = sum(s for s, n in sums) / sum(n for s, n in sums)
print(f"true mean {true:.2f}   mean of the means {of_means:.2f}   sums and counts {combined:.2f}")
```
```text
true mean 41.24   mean of the means 54.03   sums and counts 41.24
```

The average of the averages gives 54 instead of 41, because it treats the two partitions as if they were equally large. The right version makes two numbers per machine travel:

$$
\bar{x} = \frac{\sum_j \text{sum}_j}{\sum_j \text{count}_j}
$$

Spark does this by itself when you use `avg`. But if you write a summary function yourself, you have to think about it. The median cannot be composed even this way, and in fact Spark offers an approximate version.

### Step 3: counting before leaving

How many views did each product get? We do the shuffle in two ways: sending all the rows, or counting at home first.

```python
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
```
```text
rows moved, sending everything: 874,761
rows moved, counting first:     15,005   same result: True
```

Same result, but 15,000 rows travelling instead of 875,000: **58 times fewer**. The first figure confirms the formula: one million times 7/8 is 875,000.

Spark does it by itself when you group and add with its own functions. It cannot if you hand it an arbitrary Python function: it does not know whether it can be split. That is why it pays to use Spark's functions whenever they exist.

### Step 4: noting down instead of doing

`Lazy` is a table that remembers the steps. The work starts with `collect`, which can run them as written or look at all of them first.

```python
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
```
```text
after writing the query, steps noted: 2   rows read: 0
optimise=False  cells read 3,000,000  rows in the result 550,940
optimise=True   cells read 2,000,000  rows in the result 550,940
```

The `product` column is needed neither by the filter nor by the result, so the optimised version does not read it. Here you save a third. In a real table with 200 columns, of which you need five, you save almost everything.

### Step 5: moving or copying

We want to add to every view the price of the product. We count how many rows travel in the two cases.

```python
products = pd.DataFrame({"product": np.arange(20_000), "price": rng.gamma(3, 10, 20_000).round(2)})
products = products.sample(frac=1, random_state=0)          # in no particular order
views_table = [p[["product", "seconds"]] for p in parts]

_, moved_events = shuffle(views_table, "product")
_, moved_products = shuffle(split(products, 8), "product")
print(f"shuffle join:   {moved_events + moved_products:>9,} rows travel")
print(f"broadcast join: {len(products) * 7:>9,} rows travel")      # a copy to the other 7
joined = [p.merge(products, on="product") for p in views_table]    # each at home, no trips
print("rows joined:", sum(map(len, joined)))
```
```text
shuffle join:     892,221 rows travel
broadcast join:   140,000 rows travel
rows joined: 1000000
```

Copying 20,000 products to seven machines makes 140,000 rows, against 892,000. As a formula, broadcasting pays when

$$
(n - 1) \cdot N_{\text{small}} \;<\; \frac{n - 1}{n} \cdot \left( N_{\text{large}} + N_{\text{small}} \right)
$$

that is, more or less, when the small one is over $n$ times smaller than the large one. And it must fit in the memory of every machine. Spark chooses the broadcast by itself when it believes a table is under 10 MB; if you know it is small and Spark does not realise, you can tell it.

### Step 6: the key that is too popular

Each machine works through 20,000 rows per second. See who has the most work.

```python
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
```
```text
rows per machine: [35773, 469337, 173496, 103418, 73248, 57085, 47341, 40302]
finished after 23 s, but the average machine worked 6 s
with salt:        [124749, 125458, 124884, 125550, 124870, 124996, 125070, 124423]
finished after 6 s
same result: True
```

The second machine has 469,000 rows, the others 76,000 on average. It ends in 23 seconds, and for most of that time seven machines out of eight sit idle. **Adding more would not help at all**: the popular key would still be on a single one.

With salt the rows spread out and 6 seconds are enough. The final count is identical, because partial sums of A-0, A-1, … can be added up.

For this case there was a simpler remedy, that of step 3: by counting at home, the popular key becomes a single row per machine. Salt is for when you cannot summarise first, typically in a join between large tables. Recent versions of Spark recognise many of these cases by themselves while running, with **adaptive query execution**.

### Step 7: a table with a memory

`commit` writes a data file and then a line in the log. On Monday all is well. On Tuesday someone gets the unit wrong, and then fixes it. On Wednesday a job dies halfway.

```python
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
```
```text
today: ['part-0.csv', 'part-2.csv']  total 90
version 1: ['part-0.csv', 'part-1.csv']  total 3060
```

Today the total is 90, the right one. Asking for version 1 brings back the mistake: 3,060. It helps to understand why Tuesday's report looked strange, or to repeat a training with the data of that time. It is called **time travel**.

The file `part-3.csv` is on the disk, but no version mentions it. Whoever reads the table notices nothing. With a plain folder of files they would have read half-written data.

Run it: `python learn.py run 24`.

## In production

### The training table with PySpark

**PySpark** is Spark used from Python. Here is the query of the SQL lesson, on two billion rows instead of ten thousand:

```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()                 # on Databricks `spark` already exists
orders = spark.read.table("shop.silver.orders")
customers = spark.read.table("shop.silver.customers")
cutoff = "2025-09-01"

past = orders.where(F.col("day") < cutoff)
spent = past.groupBy("customer_id").agg(
    F.count("*").alias("n_orders"),
    F.avg("amount").alias("avg_amount"),
    F.datediff(F.lit(cutoff), F.max("day")).alias("days_since_last"))
future = (orders.where((F.col("day") >= cutoff) & (F.col("day") < F.date_add(F.lit(cutoff), 30)))
                .select("customer_id").distinct().withColumn("buys_again", F.lit(1)))

table = (customers.where(F.col("joined") < cutoff)
    .withColumnRenamed("id", "customer_id")
    .join(spent, "customer_id", "left")
    .join(future, "customer_id", "left")
    .fillna({"n_orders": 0, "buys_again": 0}))

table.explain()                                            # the plan: nothing has run yet
table.write.mode("overwrite").saveAsTable("shop.gold.training_2025_09")     # now it runs

# the same in SQL, if you prefer: spark.sql("SELECT ... FROM shop.silver.orders ...")
```

In the text printed by `explain()` look for two words: `Exchange` is a shuffle, `BroadcastHashJoin` is a join in which the large table does not move. The fewer `Exchange`s, the better.

### Where machine learning comes in

Usually Spark **prepares** the data and an ordinary library trains the model. The final table has one row per customer: even with two billion views, 5 million customers with 40 columns fit in a single machine. The typical route is:

1. Spark summarises billions of events into a small table;
2. `table.toPandas()` brings it to the driver, and there you train with scikit-learn or LightGBM;
3. Spark distributes the **predictions** over millions of customers.

For the third step each partition arrives as a series of pandas tables, and the model is loaded only once:

```python
def predict(batches):
    model = load_model()                                   # once per partition, not per row
    for batch in batches:
        batch["score"] = model.predict_proba(batch[FEATURES])[:, 1]
        yield batch[["customer_id", "score"]]

scores = table.mapInPandas(predict, schema="customer_id long, score double")
scores.write.mode("overwrite").saveAsTable("shop.gold.scores")
```

### What Databricks adds

Spark is free and open source, but someone has to start the machines, install it and keep it up to date. Databricks does it for you, and around it puts what a team needs:

| Piece | What it is for |
|---|---|
| Notebooks and jobs | Writing code together, then running it at fixed times |
| Delta Lake | Tables with a log, versions and safe changes |
| Unity Catalog | Who can read what, and where each table comes from |
| MLflow | Experiments and a model registry, the topic of a coming lesson |
| SQL warehouse | Fast SQL queries for analysts |

Table names have three levels, `catalog.schema.table`. Often the schema says how clean the data are. This is the **medallion architecture**:

- **bronze**: the raw data, as they arrived;
- **silver**: cleaned, without duplicates, with the right types;
- **gold**: summarised, ready for a report or for a model.

Always keep the bronze. If you discover a mistake in the cleaning, you can redo everything from there.

To practise there is the **Databricks Free Edition**, free and meant for learners. Spark alone installs on your computer with `pip install pyspark` (it needs Java) and works on a single machine too.

Careful with time travel: with the normal settings you can rely on the last 7 days. If you want to be able to repeat a training after months, extend the retention or save a copy of the table you used.

### Do you really need it?

| Your data | What to use |
|---|---|
| Fit in memory | pandas |
| Up to tens of GB | Polars or DuckDB, on a single machine |
| Already in a data warehouse | SQL, right where they are |
| Hundreds of GB or more, or many shared pipelines | Spark |

A cluster is paid by the hour, even while you think. Always set **automatic shutdown** after a few minutes of inactivity, and develop on a 1% sample before launching everything.

## Where it breaks

**`collect()` on a huge table.** It brings all the rows to the driver, which runs out of memory and brings the job down. Use `show(20)`, `limit` or save to a table.

**Doing the same work three times.** Spark is lazy: if you ask for three results from the same table, it may recompute it from scratch three times. With `cache()` it keeps it in memory, or you can save it.

**Row-by-row Python functions.** A **UDF** (*user-defined function*, one you wrote) moves the data from Spark to Python and back, and is often many times slower. Look in `pyspark.sql.functions` first.

**Millions of tiny files.** A job that writes every minute leaves thousands of files of a few kilobytes, and opening them costs more than reading them. Delta tables are compacted with `OPTIMIZE`.

**Adding machines to cure skew.** The most popular key decides the time. First count the rows per key and look at the top ten.

**A join with repeated keys.** The fan-out of the SQL lesson is worse here: one billion rows become a hundred billion, and the cluster works all night before crashing.

## Key terms

| Term | What it means |
|---|---|
| Cluster | A group of machines working together |
| Driver, executor | Who organises the work and who carries it out |
| Partition | A piece of a table, on one machine |
| Shuffle | Rows travelling to meet others with the same key |
| Transformation, action | What Spark notes down, and what starts the work |
| Broadcast join | Joining by copying the small table to every machine |
| Skew | A key so frequent that it overloads one machine |
| Salt | A random number added to the key to spread it |
| Parquet | A file format that stores data by columns |
| Delta Lake | Parquet files plus a log saying which ones are valid |
| Time travel | Reading an earlier version of a table |
| Medallion | Data organised into bronze, silver and gold |

## Exercise: Moving as little as possible

Rewrite two Spark operations on plain lists. Each inner list plays the part of a partition, and `place` decides where a key goes.

- **`group_mean`** computes the mean per key. Each partition first sums up its own rows, then sends only the summaries. *Hint: the mean of two means is wrong. Let the sum and the count travel, and divide at the end.*
- **`salted_join`** joins two tables when one key is much more frequent than the others. The rows of that key are spread over several partitions by adding a number, the *salt*; the small table, for that key, must be copied to each of them. *Hint: use `(key, salt)` as the new key on both sides, but put the original back in the result.*

The result must be identical with and without salt. What changes is the busiest partition.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 24
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** A job takes 100 minutes on one machine, and 10 minutes cannot be split. How long does it take with 9 machines? And with 90? *Hint: 10 fixed minutes plus 90 divided by the number of machines.*
2. **Variance in pieces.** Compute the variance of `seconds` with only three numbers travelling per partition. *Hint: count, sum and sum of squares. The variance is the mean of the squares minus the square of the mean.*
3. **Salt in a join.** Join `views_table` to `products` with a shuffle and with salt. The product table must be copied eight times, once for each salt value: why? *Hint: a view with salt 3 looks for a product with salt 3.*
4. **Real Spark.** Redo the training table of the SQL lesson with PySpark, on your computer or on Databricks Free Edition. Read the plan with `explain()` and count the `Exchange`s. *Hint: start from files created with `to_csv`, read with `spark.read.csv(..., header=True, inferSchema=True)`.*

**Done when** you can look at a Spark plan, point to where the shuffle happens, say roughly how many rows move and what you would change to move fewer.

## Check your understanding

**1. Each machine computes the average of its partition. How do you get the average of all the data?**

- **A.** I average the averages
- **B.** I ask each machine for sum and count, then divide the total of the sums by the total of the counts
- **C.** I keep the average of the largest partition

<details>
<summary>Answer</summary>

**B.** Partitions can have different sizes. In the lesson the average of the averages gives 54.03 instead of 41.24.

</details>

**2. Which of these operations causes a shuffle?**

- **A.** Filtering the rows whose country is Italy
- **B.** Adding a column computed from the row itself
- **C.** Grouping by customer

<details>
<summary>Answer</summary>

**C.** The rows of one customer are scattered, and to be added up they must meet on the same machine. Filters and new columns happen on the spot.

</details>

**3. You write five transformations in Spark and the cell finishes in an instant. What happened?**

- **A.** Nothing: Spark only noted down what to do
- **B.** The cluster is very fast
- **C.** The transformations failed without a warning

<details>
<summary>Answer</summary>

**A.** Spark is lazy. It works when you ask for a result, for example with `show()` or `write`.

</details>

**4. A job is stuck at 99% and a single task has been running for an hour. What is the main suspect?**

- **A.** One key much more frequent than the others
- **B.** A syntax error
- **C.** The source database is empty

<details>
<summary>Answer</summary>

**A.** All the rows with that key end up on a single machine, and the others wait for it. It is called skew.

</details>

**5. Your data are a 3 GB file and the computer has 16 GB of memory. What do you use?**

- **A.** A 10-machine Spark cluster
- **B.** A single computer, with pandas, Polars or DuckDB
- **C.** A NoSQL database

<details>
<summary>Answer</summary>

**B.** Splitting the work has a fixed cost. Below tens of gigabytes a single machine is usually faster and simpler.

</details>

## Go deeper

- [Spark: Getting Started con PySpark SQL](https://spark.apache.org/docs/latest/sql-getting-started.html)
- [Databricks: medallion architecture](https://docs.databricks.com/aws/en/lakehouse/medallion)
- [Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition)

---

[← 23. SQL for machine learning](../23-sql-for-ml/README.md) &nbsp;·&nbsp; [25. Real-time data: Kafka and feature stores →](../25-streaming-features/README.md)
