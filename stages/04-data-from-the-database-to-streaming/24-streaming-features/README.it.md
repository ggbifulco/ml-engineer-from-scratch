[ML Engineer from scratch](../../../README.it.md) / [I dati, dal database allo streaming](../README.it.md)

# Dati in tempo reale: Kafka e feature store

Una carta rubata viene usata sei volte in mezz'ora, e i dati di ieri notte non lo sanno. Costruisci un log di eventi, conteggi sugli ultimi minuti, la gestione dei ritardi e un feature store.

[English](README.md) · Italiano &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/24-streaming-features/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/streaming-features)

## A cosa serve

Sono le 11:08. Qualcuno ha rubato una carta di credito e la usa: 55 euro, poi 13, poi 48, poi 46. Quattro pagamenti in sette minuti.

Il modello antifrode guarda ogni pagamento. Preso da solo, 48 euro è un importo normalissimo. A tradire il ladro è il **ritmo**: quella carta di solito fa un acquisto ogni due o tre giorni. Il modello però usa le feature calcolate stanotte, e alla domanda "quanti pagamenti di recente?" risponde zero. Se ne accorgerà domani.

Le lezioni su SQL e Spark lavorano a **batch**: raccogli i dati di una giornata, poi li elabori tutti insieme. Per molti problemi va benissimo. Per una frode in corso serve invece lo **streaming**: ogni evento viene elaborato appena arriva.

In questa lezione costruisci i pezzi che servono:

- un registro di eventi come quello di **Kafka**, il sistema più usato per farli viaggiare;
- un contatore degli ultimi dieci minuti, che non si sbaglia dopo un guasto;
- una regola per gli eventi che arrivano in ritardo;
- un **feature store**, che dà le stesse feature al training e all'app.

E misuri quanto vale: con la stessa quantità di pagamenti bloccati, le frodi trovate passano dal 2% al 79%.

## Come funziona

### Un registro in cui si scrive solo in fondo

Un **evento** è un fatto avvenuto in un certo momento: "la carta 1249 ha pagato 13,71 euro alle 11:10". Kafka lo conserva in un **topic**, una specie di diario: si aggiunge in fondo e non si cancella niente di quello che è scritto sopra, almeno finché non scade il tempo di conservazione che hai scelto.

Chi scrive si chiama **producer**, chi legge **consumer**. Per reggere molto traffico il topic è diviso in **partizioni**, ognuna su una macchina. La posizione di un evento nella sua partizione è l'**offset**.

![Un topic con tre partizioni](figures/topic.it.svg)

*I pagamenti di Ada finiscono sempre nella partizione 0, uno dopo l'altro.*

Chi sceglie la partizione? La **chiave** dell'evento, con la stessa idea dello shuffle di Spark:

$$
\text{partizione} = \text{hash}(\text{chiave}) \bmod P
$$

$P$ è il numero di partizioni e $\bmod$ il resto della divisione. Stessa chiave, stessa partizione, quindi **i pagamenti di una carta restano in ordine**. Tra partizioni diverse, invece, l'ordine non è garantito.

### Il segnalibro

Quando un consumer legge un evento, l'evento resta dov'è. Il consumer si ricorda solo a che punto è arrivato, come con un segnalibro.

![Due programmi leggono lo stesso topic](figures/readers.it.svg)

*Il modello antifrode è quasi in pari, il report di stanotte è indietro. Non si disturbano.*

È il motivo per cui Kafka piace alle aziende: il sistema dei pagamenti scrive una volta, e dieci gruppi diversi leggono quando vogliono. Se domani ne arriva un undicesimo, può ricominciare dall'inizio.

### Contato due volte

Il segnalibro si scrive **dopo** aver fatto il lavoro. Se il programma si blocca proprio in mezzo, alla ripartenza rilegge un evento già contato.

![Un guasto tra il conteggio e l'offset](figures/crash.it.svg)

*Scrivendo il segnalibro prima del lavoro succederebbe il contrario: l'evento andrebbe perso.*

Questa garanzia si chiama **at least once**, "almeno una volta": niente si perde, qualcosa può ripetersi. Il rimedio è rendere il lavoro **idempotente**, cioè tale che ripeterlo non cambi il risultato. Basta un codice unico per ogni evento e una memoria di quelli già visti.

### Gli ultimi dieci minuti

La feature che ci serve è un conteggio su una **finestra scorrevole** (*sliding window*):

$$
c(t) = \text{numero di eventi con istante } t_i \text{ tale che } t - 600 < t_i \le t
$$

A ogni evento nuovo aggiungi lui e togli quelli più vecchi di 600 secondi.

![La finestra scorre in avanti](figures/windowed.it.svg)

*Al secondo 650 il pagamento del secondo 0 è uscito dalla finestra.*

Non serve ricontare tutto: ogni evento entra una volta ed esce una volta. Così il lavoro per evento resta minimo anche con milioni di carte.

### Quando è successo e quando è arrivato

Un cliente paga dal telefono in galleria. Il pagamento avviene al minuto 2, ma arriva ai nostri sistemi al minuto 14. In quale finestra va contato?

![Eventi avvenuti prima e arrivati dopo](figures/late.it.svg)

*I due punti rossi appartengono alla prima finestra, ma arrivano quando dovrebbe essere già chiusa.*

Di solito conta quando è **successo** (*event time*), non quando è arrivato (*processing time*). Ma allora quando si può chiudere una finestra, se qualcuno è ancora in galleria? Si decide quanto aspettare, $d$, e si calcola la **watermark**:

$$
W = \max_i(t_i) - d
$$

È l'istante dell'evento più recente visto finora, meno l'attesa. Quando $W$ supera la fine di una finestra, quella finestra si chiude. Chi arriva dopo resta fuori. Aspettare di più vuol dire perdere meno eventi e avere il risultato più tardi: non esiste una scelta giusta per tutti.

### Una definizione, due copie

Hai un conteggio aggiornato al secondo. Ora servono due cose opposte:

- il **training** vuole milioni di righe, ognuna con il valore che la feature aveva **in quel momento**;
- l'**app** vuole un solo valore, l'ultimo, in pochi millisecondi.

![Il feature store scrive in due posti](figures/store.it.svg)

*Se la definizione è una sola, i due valori non possono divergere.*

Un **feature store** fa questo: calcola una volta e scrive in due archivi. Quello **offline** conserva tutta la storia, quello **online** solo l'ultimo valore, in un database velocissimo come **Redis**.

Per il training l'operazione giusta è una **point-in-time join**: a ogni pagamento si abbina l'ultimo valore noto **prima** di lui, mai uno successivo. È il cutoff della lezione su SQL, con un taglio diverso per ogni riga.

### Stare al passo

Se arrivano $\lambda$ eventi al secondo e ne sai elaborare $\mu$, l'arretrato cresce a velocità $\lambda - \mu$:

$$
\text{arretrato dopo } t \text{ secondi} = (\lambda - \mu) \cdot t
$$

$\lambda$ (lambda) e $\mu$ (mi) sono solo i nomi tradizionali per arrivi e capacità. L'arretrato si chiama **lag**, ed è la prima cosa da sorvegliare: con un lag di dieci minuti, "gli ultimi dieci minuti" sono già passati.

Per lavorare in parallelo i consumer formano un **gruppo**, e ogni partizione viene data a uno solo di loro. Quindi:

$$
\text{consumer che lavorano} = \min(\text{consumer}, \text{partizioni})
$$

Con 4 partizioni, l'ottavo consumer sta a guardare.

## Scriviamo il codice

### Passo 1: un topic

`crc32` trasforma un testo in un numero, sempre lo stesso. Il resto della divisione per 3 dà la partizione.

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

Ada e Bruno capitano nella stessa partizione, Carla in un'altra. I tre pagamenti di Ada si rileggono nell'ordine giusto: 12, 15, 900.

`read` non toglie niente. Chiunque può rileggere dall'offset che vuole.

### Passo 2: un guasto nel momento peggiore

Il consumer somma la spesa di ogni cliente. Lo facciamo cadere dopo il terzo evento, contato ma non ancora annotato, poi ne avviamo un altro che riparte dall'ultimo offset scritto.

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

Nel primo caso Ada risulta aver speso 942 euro invece di 927: i suoi 15 euro sono stati contati due volte. Con l'elenco degli eventi già visti il totale torna giusto.

Qui `seen` sta in memoria e sopravvive perché il guasto è finto. In un sistema vero il totale e l'ultimo evento contato si salvano **insieme**, nella stessa operazione sul database.

### Passo 3: la finestra scorrevole

`deque` è una lista da cui si toglie in fretta il primo elemento.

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

Al secondo 650 entra un pagamento da 10 e ne esce uno da 20: il conteggio resta 3, il totale scende a 55. Al 1.200 restano solo gli ultimi due.

Il totale si aggiorna con una somma e una sottrazione, senza ripassare tutti gli eventi. In produzione serve una finestra per ogni carta.

### Passo 4: chi arriva tardi

Dieci eventi, con il minuto in cui sono avvenuti e quello in cui sono arrivati. Contiamo quanti ce ne sono in ogni finestra di dieci minuti, in tre modi.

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

- **Per ora di arrivo**: 4 invece di 6 nella prima finestra. Due pagamenti sono finiti in quella sbagliata, e nessuno se ne accorge.
- **Per ora dell'evento, senza aspettare**: la finestra si chiude al minuto 12 e un evento resta fuori.
- **Aspettando 5 minuti**: i conti tornano, ma il risultato è pronto al minuto 18.

Per un report 6 minuti in più non contano niente. Per bloccare una frode sono troppi, e infatti lì si preferisce un conteggio immediato, forse incompleto, che si aggiorna quando arriva il resto.

### Passo 5: due versioni della stessa feature

Creiamo 30 giorni di pagamenti di 4.000 carte. Il 3% delle carte viene rubato e usato da 4 a 8 volte in mezz'ora. Per ogni pagamento calcoliamo quanti ne aveva fatti la stessa carta: nel giorno precedente, contati a mezzanotte, oppure negli ultimi dieci minuti.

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

Sono i pagamenti di una carta rubata. Il conteggio di mezzanotte dice sempre zero, perché a mezzanotte non era ancora successo niente. Quello in tempo reale sale: 0, 1, 2, 3, 4.

`searchsorted` trova in un elenco ordinato la posizione di un valore. La differenza tra due posizioni è il numero di eventi in mezzo.

### Passo 6: quanto vale la freschezza

Tre modelli uguali, con feature diverse. Addestriamo sui primi 20 giorni e proviamo sugli ultimi 10. L'ufficio antifrode può bloccare il 2% dei pagamenti: quante frodi ci sono dentro?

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

![Frodi trovate con feature diverse](figures/fresh.it.svg)

*Stesso modello, stesso numero di pagamenti bloccati.*

L'importo da solo non dice niente: bloccando il 2% a caso si troverebbe circa il 2% delle frodi. Il conteggio notturno non aggiunge nulla. Quello degli ultimi dieci minuti porta al 79%. Il resto è difficile da prendere, perché il **primo** pagamento di un ladro è uguale a tutti gli altri.

Questa è la domanda da farsi prima di costruire un sistema in tempo reale: **quanto migliora la decisione se il dato è fresco?** Per una frode, moltissimo. Per prevedere chi disdice l'abbonamento tra un mese, quasi niente.

### Passo 7: un piccolo feature store

`merge_asof` di pandas è la point-in-time join: per ogni domanda, l'ultimo valore precedente o uguale a quell'istante.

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

Per la carta 7 al minuto 4 il valore è 1, al minuto 8 è 2. Il 3, arrivato al minuto 9, non compare, ed è giusto così: in quel momento non esisteva ancora.

Guarda la seconda riga. Al minuto 40 l'ultimo valore ha 31 minuti, e il negozio risponde `None` invece di 3. Un valore scaduto è peggio di uno mancante, perché sembra buono. Nella lezione sul training-serving skew vedrai che cosa succede quando le due copie non coincidono.

### Passo 8: un picco di traffico

Un consumer elabora 500 eventi al secondo. Ne arrivano 800, ma durante i saldi, dal minuto 10 al 30, diventano 3.000.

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

![L'arretrato durante un picco](figures/lag.it.svg)

*Con 2 consumer l'arretrato non si smaltisce nemmeno in un'ora.*

Con 4 consumer si arriva a dieci minuti di ritardo, e si torna in pari solo al minuto 46. Raddoppiarli senza cambiare le partizioni non sposta un numero: la terza riga è identica alla seconda. Con 8 partizioni il picco passa inosservato.

Le partizioni conviene quindi abbondarle dall'inizio. Aggiungerne dopo si può, ma cambia il resto della divisione, e gli eventi nuovi di una carta finiscono in una partizione diversa da quelli vecchi.

Per eseguirlo: `python learn.py run 24`.

## In produzione

### Un consumer vero

Con `confluent-kafka`, una delle librerie più usate per Python. Riconosci tutto: la chiave, l'offset, l'ordine delle operazioni.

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

Scrivere l'offset dopo **ogni** evento è sicuro ma lento. Di solito lo si fa ogni qualche centinaio: in caso di guasto se ne rileggono un po' di più, e tanto il lavoro è idempotente.

Per provare Kafka sul tuo PC basta un container; la guida rapida del sito ufficiale dà il comando.

### Le finestre senza scriverle a mano

Per finestre, ritardi e guasti esistono strumenti apposta. Se hai già Spark, la sua versione per lo streaming usa quasi lo stesso codice della lezione scorsa:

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

**Flink** è l'alternativa più diffusa quando servono risposte in meno di un secondo.

### Un feature store vero

**Feast** è open source. Descrivi le feature una volta, poi le chiedi in due modi:

```python
FEATURES = ["card_activity:payments_10m", "card_activity:total_10m"]

# training: for every payment, the value known at that moment
training = store.get_historical_features(entity_df=payments, features=FEATURES).to_df()

# app: the last value, in milliseconds
row = store.get_online_features(features=FEATURES, entity_rows=[{"card": 1249}]).to_dict()

# the streaming job writes here, in both archives at once
store.push("card_activity_source", new_values, to=PushMode.ONLINE_AND_OFFLINE)
```

Nella definizione di ogni gruppo di feature c'è un `ttl` (*time to live*), l'età massima: è il nostro `max_age`. Databricks, SageMaker e Vertex AI hanno il loro feature store, con le stesse due metà.

### Ti serve il tempo reale?

| Quanto deve essere fresco | Esempi | Soluzione |
|---|---|---|
| Un giorno | Disdette, previsioni di vendita | Una query SQL ogni notte |
| Un'ora | Scorte, prezzi | La stessa query, più spesso |
| Calcolabile dalla richiesta stessa | Ora del giorno, importo, differenza dal solito | Nessuno streaming: si calcola nell'app |
| Pochi secondi | Frodi, che cosa sta guardando adesso l'utente | Streaming |

Un sistema in tempo reale va sorvegliato giorno e notte, e costa molto più di una query notturna. Parti dal batch, misura quanto migliorerebbe il modello con dati più freschi, come nel passo 6, e solo allora decidi. Anche un feature store ha senso quando più modelli usano le stesse feature: per un modello solo bastano una tabella e un po' di disciplina.

## Errori tipici

**Eventi senza chiave.** Kafka li distribuisce come capita e l'ordine si perde: potresti leggere "rimborsato" prima di "pagato". Usa come chiave ciò di cui vuoi conservare l'ordine.

**Una chiave troppo popolare.** Se metà degli eventi viene da un solo negozio e la chiave è il negozio, una partizione scoppia e le altre dormono. È lo stesso skew di Spark.

**Fidarsi di "exactly once".** Kafka lo garantisce quando legge e scrive dentro Kafka. Se scrivi in un altro database o mandi un'email, i doppioni li devi gestire tu.

**Contare anche l'evento attuale.** Nel training il conteggio comprende il pagamento in esame, nell'app no, perché non è ancora arrivato. Un numero di differenza, e il modello sbaglia. Decidi una volta e scrivilo nella definizione.

**Training con feature troppo fresche.** Se in produzione il conteggio arriva con 30 secondi di ritardo, il training deve usare valori vecchi di 30 secondi. Altrimenti impara da informazioni che non avrà.

**Nessun allarme sul lag.** Il sistema funziona, risponde, non dà errori, e intanto lavora su dati di un'ora fa. Controlla l'età dell'ultimo evento elaborato, non solo se il programma è acceso.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Batch, streaming | Elaborare tutto insieme ogni tanto, oppure un evento alla volta appena arriva |
| Topic | Un registro di eventi, in cui si scrive solo in fondo |
| Producer, consumer | Chi scrive gli eventi e chi li legge |
| Offset | La posizione di un evento nella sua partizione |
| At least once | Niente si perde, qualcosa può ripetersi |
| Finestra scorrevole | Gli eventi degli ultimi N minuti, aggiornati di continuo |
| Event time | Il momento in cui un evento è avvenuto |
| Watermark | L'istante oltre il quale non si aspettano più ritardatari |
| Lag | Gli eventi arrivati e non ancora elaborati |
| Feature store | Un archivio di feature con una definizione e due copie |
| Point-in-time join | Abbinare a ogni riga il valore noto in quel momento |
| TTL | L'età massima oltre la quale un valore non è più valido |

## Esercizio: Contare gli ultimi minuti senza sbagliare

Gli eventi arrivano ripetuti, in disordine e a volte troppo tardi. Scrivi la classe che tiene i conteggi per un modello antifrode.

- **`add`** registra un evento. Un doppione non si conta e un evento oltre il ritardo ammesso si rifiuta. *Suggerimento: controlla prima i doppioni e poi il ritardo. L'orologio, `newest`, può solo andare avanti.*
- **`value`** dà numero e totale degli eventi negli ultimi `size` secondi. *Suggerimento: gli eventi possono arrivare in disordine, quindi non basta togliere i primi della lista.*
- **`forget`** libera la memoria. *Suggerimento: `now` può essere indietro di `lateness`, quindi un evento serve finché è più recente di `newest - lateness - size`. E un codice già visto si può dimenticare solo quando un suo doppione verrebbe comunque rifiutato.*

Senza `forget` il programma funziona benissimo per una settimana, poi finisce la memoria.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 24
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Arrivano 1.200 eventi al secondo e ne elabori 1.000. Quanti sono in attesa dopo un'ora? Se poi gli arrivi scendono a 700, quanto ci vuole per tornare in pari? *Suggerimento: prima la crescita al secondo, poi lo smaltimento al secondo.*
2. **Quanto aspettare.** Aggiungi a `arrivals` venti eventi con ritardi a caso e disegna, per attese da 0 a 15 minuti, gli eventi persi e il minuto in cui è pronta la prima finestra. *Suggerimento: `rng.exponential(3)` dà molti ritardi brevi e pochi lunghi.*
3. **Una finestra diversa.** Rifai i passi 5 e 6 con finestre da 2, 30 e 120 minuti. Quale trova più frodi? Perché una finestra lunghissima smette di aiutare? *Suggerimento: basta cambiare l'ultimo parametro di `add_counts`.*
4. **Kafka vero.** Avvia Kafka in un container, scrivi un producer che invia i pagamenti del passo 5 e un consumer che aggiorna i conteggi. Fermalo a metà e riavvialo: i totali devono tornare. *Suggerimento: usa la carta come chiave e un `id` unico in ogni evento.*

**Hai finito quando** puoi interrompere il consumer in un momento qualsiasi, riavviarlo e ottenere gli stessi conteggi, e sai dire quanti secondi ha il valore più vecchio che l'app può ricevere.

## Mettiti alla prova

**1. In Kafka, quando sei sicuro che due eventi vengano letti nell'ordine in cui sono arrivati?**

- **A.** Sempre
- **B.** Quando sono nella stessa partizione, per esempio perché hanno la stessa chiave
- **C.** Quando sono dello stesso giorno

<details>
<summary>Risposta</summary>

**B.** L'ordine vale dentro una partizione. Usando il codice della carta come chiave, i pagamenti di una carta restano in ordine.

</details>

**2. Un programma conta un evento, poi si blocca prima di scrivere l'offset. Che cosa succede alla ripartenza?**

- **A.** L'evento va perso
- **B.** L'evento viene letto e contato di nuovo
- **C.** Kafka se ne accorge e lo salta

<details>
<summary>Risposta</summary>

**B.** Si riparte dall'ultimo offset scritto. Per questo il conteggio deve riconoscere gli eventi già visti.

</details>

**3. Che cos'è una watermark?**

- **A.** Il numero massimo di eventi al secondo
- **B.** Una firma che protegge i dati
- **C.** Il momento oltre il quale non aspetti più eventi in ritardo

<details>
<summary>Risposta</summary>

**C.** Più aspetti, meno eventi perdi, ma il risultato arriva più tardi. È un compromesso da scegliere.

</details>

**4. Un topic ha 4 partizioni e i consumer del tuo gruppo sono in ritardo. Passi da 4 a 8 consumer. Che cosa cambia?**

- **A.** Il ritardo si dimezza
- **B.** Niente: quattro restano senza lavoro
- **C.** Gli eventi vengono contati due volte

<details>
<summary>Risposta</summary>

**B.** In un gruppo ogni partizione ha un solo lettore. Per andare più veloci servono più partizioni.

</details>

**5. Perché un feature store tiene due copie delle feature?**

- **A.** Per avere un backup
- **B.** Perché il training vuole lo storico e l'app vuole l'ultimo valore in pochi millisecondi
- **C.** Perché una è per i test e l'altra per la produzione

<details>
<summary>Risposta</summary>

**B.** Sono due bisogni opposti. La definizione però è una sola, così i valori coincidono.

</details>

## Per approfondire

- [Kafka: Introduction](https://kafka.apache.org/42/getting-started/introduction/)
- [Flink: event time e watermark](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/)
- [Feast: Quickstart](https://docs.feast.dev/getting-started/quickstart)

---

[← 23. Dati grandi: Spark e Databricks](../23-spark-databricks/README.it.md) &nbsp;·&nbsp; [25. La tua prima rete neurale completa →](../../05-deep-learning-basics/25-neural-network/README.it.md)
