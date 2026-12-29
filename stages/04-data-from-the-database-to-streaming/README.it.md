[ML Engineer from scratch](../../README.it.md)

# Modulo 4: I dati, dal database allo streaming

*Livello: Fondamenta.* Da dove arrivano i dati di un modello: SQL, tabelle troppo grandi per un computer solo ed eventi in tempo reale.

[English](README.md) · Italiano

## Lezioni

- **23. [SQL per il machine learning](23-sql-for-ml/README.it.md)** (140 min): I dati di un'azienda stanno in un database, non in un file CSV. Impari a unire tabelle senza gonfiare i numeri, a usare le window function e a costruire una tabella di training che non bara sul tempo.
- **24. [Dati grandi: Spark e Databricks](24-spark-databricks/README.it.md)** (145 min): Quando i dati non stanno più in un computer, il lavoro si divide fra tanti. Costruisci in miniatura partizioni, shuffle, query pigre e una tabella con le versioni: le idee dietro Spark, Databricks e Delta Lake.
- **25. [Dati in tempo reale: Kafka e feature store](25-streaming-features/README.it.md)** (145 min): Una carta rubata viene usata sei volte in mezz'ora, e i dati di ieri notte non lo sanno. Costruisci un log di eventi, conteggi sugli ultimi minuti, la gestione dei ritardi e un feature store.

## Progetto: Le stesse feature, ieri e adesso

Prendi un dataset pubblico di acquisti: calcola le feature con SQL per il training, poi ricalcolale un evento alla volta, come se arrivassero in diretta.

Circa 12 ore. **Hai finito quando:**

- [ ] Nessuna feature usa dati successivi al momento della previsione, e un test lo dimostra
- [ ] I valori calcolati in SQL e quelli in tempo reale coincidono
- [ ] Il risultato resta giusto anche con eventi doppi e in ritardo
