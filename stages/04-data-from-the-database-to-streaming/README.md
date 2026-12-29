[ML Engineer from scratch](../../README.md)

# Stage 4: Data, from the database to streaming

*Level: Foundations.* Where a model's data comes from: SQL, tables too large for a single computer and events in real time.

English · [Italiano](README.it.md)

## Lessons

- **23. [SQL for machine learning](23-sql-for-ml/README.md)** (140 min): A company's data live in a database, not in a CSV file. You learn to join tables without inflating the numbers, to use window functions and to build a training table that does not cheat about time.
- **24. [Big data: Spark and Databricks](24-spark-databricks/README.md)** (145 min): When the data no longer fit in one computer, the work is split among many. You build miniature partitions, a shuffle, lazy queries and a table with versions: the ideas behind Spark, Databricks and Delta Lake.
- **25. [Real-time data: Kafka and feature stores](25-streaming-features/README.md)** (145 min): A stolen card is used six times in half an hour, and last night's data do not know. You build an event log, counts over the last few minutes, the handling of late events and a feature store.

## Project: The same features, yesterday and now

Take a public dataset of purchases: compute the features with SQL for training, then compute them again one event at a time, as if they arrived live.

About 12 hours. **Done when:**

- [ ] No feature uses data later than the moment of the prediction, and a test proves it
- [ ] The values computed in SQL and those in real time match
- [ ] The result stays right even with repeated and late events
