[ML Engineer from scratch](../../../README.it.md) / [I dati, dal database allo streaming](../README.it.md)

# Dati grandi: Spark e Databricks

Quando i dati non stanno più in un computer, il lavoro si divide fra tanti. Costruisci in miniatura partizioni, shuffle, query pigre e una tabella con le versioni: le idee dietro Spark, Databricks e Delta Lake.

[English](README.md) · Italiano &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/24-spark-databricks/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/spark-databricks)

## A cosa serve

La query della lezione scorsa girava su 10.000 ordini. Ora il negozio è diventato grande e registra ogni pagina vista: due miliardi di righe al mese, 400 gigabyte. Il tuo computer ha 16 GB di memoria. `pd.read_csv` si pianta dopo un minuto.

Puoi comprare un computer più grande, e finché basta è la scelta giusta. Prima o poi però non basta più. L'altra strada è usarne tanti insieme.

Immagina di dover contare i voti di una città. Una persona sola ci metterebbe settimane. Quindi ogni seggio conta i suoi e comunica un totale, e un ufficio somma i totali. **Spark** funziona così: divide la tabella in pezzi, li distribuisce a molte macchine e mette insieme i risultati. **Databricks** è l'azienda, fondata da chi ha creato Spark, che lo offre già pronto sul cloud insieme a tutto quello che gli sta intorno.

Spark e Databricks compaiono in molti annunci per ML engineer, anche in Italia. Il codice è facile da imparare, perché somiglia a SQL e a pandas. Difficile è capire perché lo stesso codice a volte finisce in due minuti e a volte in tre ore. In questa lezione costruisci i meccanismi in Python, così impari a riconoscere i colpevoli:

- lo **shuffle**, cioè le righe che viaggiano tra le macchine;
- una **chiave troppo popolare**, che carica una macchina sola;
- un'**unione** fatta nel modo sbagliato.

## Come funziona

### Un direttore e tanti operai

Un gruppo di macchine che lavorano insieme si chiama **cluster**. Una di loro, il **driver**, esegue il tuo programma e organizza il lavoro. Le altre, gli **executor**, lo svolgono.

![Un driver e quattro executor](figures/cluster.it.svg)

*Ogni pezzo della tabella si chiama partizione. Una macchina ne lavora più di una alla volta.*

Una tabella di Spark si chiama **DataFrame**, come in pandas. La differenza è che non sta in nessun posto preciso: è l'insieme delle sue **partizioni**, sparse nel cluster. Il lavoro su una partizione si chiama **task**.

### Dieci macchine non vanno dieci volte più veloci

Una parte del lavoro non si può dividere: leggere l'elenco dei file, sommare i totali, salvare il risultato. Se quella parte è una frazione $s$ del tempo, con $n$ macchine il guadagno è

$$
\text{volte più veloce} = \frac{1}{s + \dfrac{1 - s}{n}}
$$

Il primo pezzo del denominatore non cambia mai, il secondo si divide per $n$. Con $s = 0{,}1$ e tantissime macchine il secondo sparisce e resta $1 / 0{,}1 = 10$: **mai più di 10 volte**, nemmeno con mille macchine. È la **legge di Amdahl**.

![Il guadagno si appiattisce](figures/speedup.it.svg)

*Basta un 2% di lavoro non divisibile e 64 macchine rendono come 28.*

### Lo shuffle, la parte cara

Alcune operazioni si fanno sul posto. Per filtrare le righe italiane, ogni macchina guarda le sue e non parla con nessuno. Si dicono operazioni **strette**.

Contare le viste **per prodotto** è diverso. Le righe del prodotto A sono sparse ovunque, e qualcuno deve averle tutte davanti. Quindi ogni riga parte verso la macchina scelta dalla sua chiave, di solito con il resto di una divisione. È lo **shuffle**, il "mescolamento".

![Ogni chiave viaggia verso la sua macchina](figures/shuffle.it.svg)

*La rete è molto più lenta della memoria. Per questo lo shuffle domina quasi sempre il tempo totale.*

Quante righe viaggiano? Con $n$ macchine, una riga si trova già al posto giusto una volta su $n$. Le altre partono:

$$
\text{righe spostate} \approx N \cdot \frac{n - 1}{n}
$$

Con 8 macchine viaggiano 7 righe su 8. Raggruppare, unire, ordinare ed eliminare i doppioni provocano tutti uno shuffle.

### La pigrizia è una virtù

Quando scrivi `df.filter(...)`, Spark non filtra niente. **Annota**. Il lavoro comincia solo quando chiedi un risultato: mostrare delle righe, contarle, salvarle. Le prime si chiamano **trasformazioni**, le seconde **azioni**.

Aspettare conviene, perché Spark vede tutta la richiesta prima di partire e può riordinarla.

![Spark legge solo le colonne che servono](figures/lazy.it.svg)

*Se alla fine ti serve solo una colonna, perché leggere le altre?*

Funziona bene con il formato **Parquet**, che salva i dati per colonne: ogni colonna si può leggere da sola. In un CSV, per arrivare alla terza bisogna passare dalle prime due.

### Due modi di unire

Per unire due tabelle grandi si fa lo shuffle di entrambe: le righe con la stessa chiave si incontrano sulla stessa macchina. Se però una è piccola, c'è una scorciatoia: **copiarla intera su ogni macchina**. La grande non si muove.

![Shuffle join e broadcast join](figures/broadcast.it.svg)

*Il broadcast join manda in giro la tabella piccola invece di quella grande.*

### Una macchina sola non finisce mai

Un'operazione distribuita termina quando termina la macchina **più lenta**:

$$
T = \max(t_1, t_2, \dots, t_n)
$$

Se una chiave è molto più frequente delle altre, la sua macchina riceve una montagna di righe. Si chiama **skew**, "squilibrio" (nella lezione sul training-serving skew la stessa parola indicherà un'altra cosa).

![Righe per macchina con e senza salt](figures/skew.it.svg)

*Il prodotto in promozione ha quasi metà delle viste, e tutte vanno alla seconda macchina.*

Un rimedio è il **salt**, il "sale": aggiungi alla chiave un numero a caso da 0 a 7, così il prodotto A diventa A-0, A-1, …, A-7 e si distribuisce su otto macchine. Poi sommi gli otto risultati parziali.

### Una tabella con le versioni

I dati stanno in file su uno spazio condiviso, come S3. I file da soli hanno un problema: se un job si interrompe mentre scrive, restano dati a metà e chi legge non lo sa.

**Delta Lake** aggiunge un **log**: un registro che dice quali file fanno parte della tabella. Prima si scrivono i dati, poi, con un'unica operazione, la riga nel log. Finché la riga non c'è, per chi legge quei file non esistono.

![Quali file valgono in ogni versione](figures/log.it.svg)

*I file vecchi non vengono modificati. Per questo si può tornare a una versione precedente.*

Per il machine learning è utilissimo: puoi annotare "addestrato sulla versione 42" e ritrovare quei dati esatti, finché i file vecchi non vengono eliminati.

## Scriviamo il codice

Costruiamo i meccanismi con pandas, facendo finta che ogni pezzo di tabella stia su una macchina diversa.

### Passo 1: dividere e ricomporre

Un milione di visite, in otto partizioni. Ogni "macchina" somma i secondi per paese, poi si sommano le somme.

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

`iloc[i::n]` prende una riga ogni `n`, partendo dalla `i`. Il risultato è identico a quello di una macchina sola, perché una somma di somme è la somma di tutto.

Nota quanto poco viaggia: ogni macchina manda in giro **quattro numeri**, uno per paese, non 125.000 righe.

### Passo 2: la media non si divide così

Con somme, conteggi, minimi e massimi il trucco funziona sempre. Con la media no. Prendiamo due partizioni diverse tra loro: una con 300.000 visite italiane, l'altra con le sole visite lunghe.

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

La media delle medie dà 54 invece di 41, perché tratta le due partizioni come se fossero ugualmente grandi. La versione giusta fa viaggiare due numeri per macchina:

$$
\bar{x} = \frac{\sum_j \text{somma}_j}{\sum_j \text{conteggio}_j}
$$

Spark lo fa da solo quando usi `avg`. Ma se scrivi tu una funzione di riassunto, devi pensarci. La mediana non si può comporre nemmeno così, e infatti Spark offre una versione approssimata.

### Passo 3: contare prima di partire

Quante visite ha avuto ogni prodotto? Facciamo lo shuffle in due modi: mandando tutte le righe, oppure contando prima in casa.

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

Stesso risultato, ma 15.000 righe in viaggio invece di 875.000: **58 volte meno**. La prima cifra conferma la formula: un milione per 7/8 fa 875.000.

Spark lo fa da solo quando raggruppi e sommi con le sue funzioni. Non può farlo se gli passi una funzione Python qualunque: non sa se si può spezzare. È il motivo per cui conviene usare le funzioni di Spark ogni volta che esistono.

### Passo 4: annotare invece di fare

`Lazy` è una tabella che ricorda i passi. Il lavoro parte con `collect`, che può eseguirli così come sono scritti oppure guardarli prima tutti insieme.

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

La colonna `product` non serve né al filtro né al risultato, quindi la versione ottimizzata non la legge. Qui si risparmia un terzo. In una tabella vera con 200 colonne, di cui te ne servono cinque, si risparmia quasi tutto.

### Passo 5: spostare o copiare

Vogliamo aggiungere a ogni visita il prezzo del prodotto. Contiamo quante righe viaggiano nei due casi.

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

Copiare 20.000 prodotti su sette macchine fa 140.000 righe, contro 892.000. In formula, il broadcast conviene quando

$$
(n - 1) \cdot N_{\text{piccola}} \;<\; \frac{n - 1}{n} \cdot \left( N_{\text{grande}} + N_{\text{piccola}} \right)
$$

cioè, più o meno, quando la piccola è oltre $n$ volte più piccola della grande. E deve stare nella memoria di ogni macchina. Spark sceglie il broadcast da solo quando pensa che una tabella sia sotto i 10 MB; se sai che è piccola e lui non lo capisce, glielo puoi dire.

### Passo 6: la chiave troppo popolare

Ogni macchina lavora 20.000 righe al secondo. Guarda chi ha più lavoro.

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

La seconda macchina ha 469.000 righe, le altre in media 76.000. Si finisce in 23 secondi, e per gran parte del tempo sette macchine su otto stanno ferme. **Aggiungerne altre non servirebbe a niente**: la chiave popolare starebbe comunque su una sola.

Con il salt le righe si distribuiscono e bastano 6 secondi. Il conteggio finale è identico, perché le somme parziali di A-0, A-1, … si possono sommare.

Per questo caso c'era un rimedio più semplice, quello del passo 3: contando in casa, la chiave popolare diventa una riga sola per macchina. Il salt serve quando non si può riassumere prima, tipicamente in un'unione tra tabelle grandi. Le versioni recenti di Spark riconoscono molti di questi casi da sole durante l'esecuzione, con la **adaptive query execution**.

### Passo 7: una tabella con la memoria

`commit` scrive un file di dati e poi una riga di log. Lunedì va tutto bene. Martedì qualcuno sbaglia unità di misura, e poi corregge. Mercoledì un job muore a metà.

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

Oggi il totale è 90, quello giusto. Chiedendo la versione 1 si rivede l'errore: 3.060. Serve a capire perché il report di martedì era strano, o a rifare un training con i dati di allora. Si chiama **time travel**.

Il file `part-3.csv` è sul disco, ma nessuna versione lo nomina. Chi legge la tabella non si accorge di niente. Con una cartella di file normali avrebbe letto dati a metà.

Per eseguirlo: `python learn.py run 24`.

## In produzione

### La tabella di training con PySpark

**PySpark** è Spark usato da Python. Ecco la query della lezione su SQL, su due miliardi di righe invece di diecimila:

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

Nel testo stampato da `explain()` cerca due parole: `Exchange` è uno shuffle, `BroadcastHashJoin` è un'unione in cui la tabella grande non si muove. Meno `Exchange` ci sono, meglio è.

### Dove entra il machine learning

Di solito Spark **prepara** i dati e una libreria normale addestra il modello. La tabella finale ha una riga per cliente: anche con due miliardi di visite, 5 milioni di clienti con 40 colonne stanno in una macchina sola. Il percorso tipico è:

1. Spark riassume miliardi di eventi in una tabella piccola;
2. `table.toPandas()` la porta sul driver, e lì alleni con scikit-learn o LightGBM;
3. Spark distribuisce le **previsioni** su milioni di clienti.

Per il terzo passo ogni partizione arriva come una serie di tabelle pandas, e il modello si carica una volta sola:

```python
def predict(batches):
    model = load_model()                                   # once per partition, not per row
    for batch in batches:
        batch["score"] = model.predict_proba(batch[FEATURES])[:, 1]
        yield batch[["customer_id", "score"]]

scores = table.mapInPandas(predict, schema="customer_id long, score double")
scores.write.mode("overwrite").saveAsTable("shop.gold.scores")
```

### Che cosa aggiunge Databricks

Spark è gratuito e open source, ma qualcuno deve accendere le macchine, installarlo e tenerlo aggiornato. Databricks lo fa per te, e intorno mette quello che serve a un gruppo di lavoro:

| Pezzo | A che cosa serve |
|---|---|
| Notebook e job | Scrivere codice insieme, poi farlo partire a orari fissi |
| Delta Lake | Tabelle con log, versioni e modifiche sicure |
| Unity Catalog | Chi può leggere che cosa, e da dove viene ogni tabella |
| MLflow | Esperimenti e registro dei modelli, tema di una prossima lezione |
| SQL warehouse | Query SQL veloci per chi fa analisi |

I nomi delle tabelle hanno tre livelli, `catalogo.schema.tabella`. Spesso lo schema dice quanto sono puliti i dati. È la **medallion architecture**:

- **bronze**: i dati grezzi, come sono arrivati;
- **silver**: puliti, senza doppioni, con i tipi giusti;
- **gold**: riassunti, pronti per un report o per un modello.

Tieni sempre il bronze. Se scopri un errore nella pulizia, puoi rifare tutto da lì.

Per esercitarti c'è la **Databricks Free Edition**, gratuita e pensata per chi studia. Spark da solo si installa sul PC con `pip install pyspark` (serve Java) e funziona anche con una macchina sola.

Attenzione al time travel: con le impostazioni normali puoi contare sugli ultimi 7 giorni. Se vuoi poter rifare un training dopo mesi, allunga la conservazione o salva una copia della tabella usata.

### Ti serve davvero?

| I tuoi dati | Che cosa usare |
|---|---|
| Stanno in memoria | pandas |
| Fino a decine di GB | Polars o DuckDB, su una macchina sola |
| Già in un data warehouse | SQL, lì dove sono |
| Centinaia di GB o più, o tante pipeline condivise | Spark |

Un cluster si paga a ore, anche mentre pensi. Imposta sempre lo **spegnimento automatico** dopo qualche minuto senza attività, e sviluppa su un campione dell'1% prima di lanciare tutto.

## Errori tipici

**`collect()` su una tabella enorme.** Porta tutte le righe sul driver, che finisce la memoria e fa cadere il job. Usa `show(20)`, `limit` o salva su una tabella.

**Rifare lo stesso lavoro tre volte.** Spark è pigro: se chiedi tre risultati dalla stessa tabella, può ricalcolarla tre volte da capo. Con `cache()` la tiene in memoria, oppure salvala.

**Funzioni Python riga per riga.** Una **UDF** (*user-defined function*, una funzione scritta da te) sposta i dati da Spark a Python e ritorno, ed è spesso molte volte più lenta. Prima cerca in `pyspark.sql.functions`.

**Milioni di file minuscoli.** Un job che scrive ogni minuto lascia migliaia di file da pochi kilobyte, e aprirli costa più che leggerli. Le tabelle Delta si compattano con `OPTIMIZE`.

**Aumentare le macchine per curare lo skew.** Il tempo lo decide la chiave più popolare. Prima conta le righe per chiave e guarda le prime dieci.

**Un'unione con chiavi ripetute.** Il fan-out della lezione su SQL qui è peggiore: un miliardo di righe diventa cento miliardi, e il cluster lavora tutta la notte prima di cadere.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Cluster | Un gruppo di macchine che lavorano insieme |
| Driver, executor | Chi organizza il lavoro e chi lo svolge |
| Partizione | Un pezzo di una tabella, su una macchina |
| Shuffle | Le righe che viaggiano per ritrovarsi con la stessa chiave |
| Trasformazione, azione | Ciò che Spark annota, e ciò che fa partire il lavoro |
| Broadcast join | Unire copiando la tabella piccola su ogni macchina |
| Skew | Una chiave così frequente da sovraccaricare una macchina |
| Salt | Un numero a caso aggiunto alla chiave per distribuirla |
| Parquet | Un formato di file che salva i dati per colonne |
| Delta Lake | File Parquet più un log che dice quali sono validi |
| Time travel | Leggere una versione precedente di una tabella |
| Medallion | Dati organizzati in bronze, silver e gold |

## Esercizio: Spostare il meno possibile

Riscrivi due operazioni di Spark su semplici liste. Ogni lista interna fa la parte di una partizione, e `place` decide dove va una chiave.

- **`group_mean`** calcola la media per chiave. Ogni partizione prima riassume le proprie righe, poi spedisce solo i riassunti. *Suggerimento: la media di due medie è sbagliata. Fai viaggiare somma e conteggio, e dividi alla fine.*
- **`salted_join`** unisce due tabelle quando una chiave è molto più frequente delle altre. Le righe di quella chiave si distribuiscono su più partizioni aggiungendo un numero, il *salt*; la tabella piccola, per quella chiave, va copiata in ognuna. *Suggerimento: usa `(chiave, salt)` come chiave nuova da tutte e due le parti, ma nel risultato rimetti quella originale.*

Il risultato deve essere identico con e senza salt. A cambiare è la partizione più carica.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 24
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un job dura 100 minuti su una macchina, e 10 minuti non si possono dividere. Quanto dura con 9 macchine? E con 90? *Suggerimento: 10 minuti fissi più 90 diviso il numero di macchine.*
2. **La varianza a pezzi.** Calcola la varianza di `seconds` facendo viaggiare solo tre numeri per partizione. *Suggerimento: conteggio, somma e somma dei quadrati. La varianza è la media dei quadrati meno il quadrato della media.*
3. **Il salt in un'unione.** Unisci `views_table` a `products` con lo shuffle e con il salt. La tabella dei prodotti va copiata otto volte, una per ogni valore di salt: perché? *Suggerimento: una visita con salt 3 cerca un prodotto con salt 3.*
4. **Spark vero.** Rifai la tabella di training della lezione su SQL con PySpark, sul tuo PC o su Databricks Free Edition. Leggi il piano con `explain()` e conta gli `Exchange`. *Suggerimento: parti dai file creati con `to_csv`, letti con `spark.read.csv(..., header=True, inferSchema=True)`.*

**Hai finito quando** sai guardare un piano di Spark, indicare dove avviene lo shuffle, quante righe si spostano più o meno e che cosa cambieresti per spostarne meno.

## Mettiti alla prova

**1. Ogni macchina calcola la media della sua partizione. Come ottieni la media di tutti i dati?**

- **A.** Faccio la media delle medie
- **B.** Chiedo a ogni macchina somma e conteggio, poi divido il totale delle somme per il totale dei conteggi
- **C.** Tengo la media della partizione più grande

<details>
<summary>Risposta</summary>

**B.** Le partizioni possono avere dimensioni diverse. Nella lezione la media delle medie dà 54,03 invece di 41,24.

</details>

**2. Quale di queste operazioni provoca uno shuffle?**

- **A.** Filtrare le righe con paese uguale a Italia
- **B.** Aggiungere una colonna calcolata dalla riga stessa
- **C.** Raggruppare per cliente

<details>
<summary>Risposta</summary>

**C.** Le righe di uno stesso cliente sono sparse, e per sommarle devono ritrovarsi sulla stessa macchina. Filtri e colonne nuove si fanno sul posto.

</details>

**3. Scrivi cinque trasformazioni in Spark e la cella termina in un istante. Che cosa è successo?**

- **A.** Niente: Spark ha solo annotato che cosa fare
- **B.** Il cluster è velocissimo
- **C.** Le trasformazioni sono fallite senza avvisare

<details>
<summary>Risposta</summary>

**A.** Spark è pigro. Lavora quando chiedi un risultato, per esempio con `show()` o `write`.

</details>

**4. Un job si ferma al 99% e un solo task va avanti da un'ora. Qual è il sospetto principale?**

- **A.** Una chiave molto più frequente delle altre
- **B.** Un errore di sintassi
- **C.** Il database di partenza è vuoto

<details>
<summary>Risposta</summary>

**A.** Tutte le righe con quella chiave finiscono su una macchina sola, e le altre la aspettano. Si chiama skew.

</details>

**5. I tuoi dati sono un file da 3 GB e il PC ha 16 GB di memoria. Che cosa usi?**

- **A.** Un cluster Spark da 10 macchine
- **B.** Un solo computer, con pandas, Polars o DuckDB
- **C.** Un database NoSQL

<details>
<summary>Risposta</summary>

**B.** Dividere il lavoro ha un costo fisso. Sotto le decine di gigabyte una macchina sola è di solito più veloce e più semplice.

</details>

## Per approfondire

- [Spark: Getting Started con PySpark SQL](https://spark.apache.org/docs/latest/sql-getting-started.html)
- [Databricks: medallion architecture](https://docs.databricks.com/aws/en/lakehouse/medallion)
- [Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition)

---

[← 23. SQL per il machine learning](../23-sql-for-ml/README.it.md) &nbsp;·&nbsp; [25. Dati in tempo reale: Kafka e feature store →](../25-streaming-features/README.it.md)
