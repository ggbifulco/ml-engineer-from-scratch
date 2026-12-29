[ML Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Progettare un sistema ML dall'inizio alla fine

«Vogliamo bloccare le frodi con l'AI.» Da dove cominci? Un metodo in otto passi, con i conti da fare a ogni passo, applicato a due casi completi. È anche la domanda che fanno ai colloqui.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/58-ml-system-design/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ml-system-design)

## A cosa serve

Primo giorno in una piccola banca. La direttrice ti dice: "Vogliamo bloccare le frodi con l'intelligenza artificiale. Quanto ci vuole?"

La tentazione è aprire un notebook e provare un modello. Ma ancora non sai quasi niente: che cosa succede a un pagamento sospetto? Chi lo controlla? Quanto costa disturbare un cliente onesto? In quanto tempo bisogna rispondere? Un modello eccellente che risponde in due secondi, quando la carta ne aspetta uno, non serve a nessuno.

Il **system design** è l'arte di rispondere a queste domande prima di scrivere codice. Hai già tutti i pezzi: dati, modelli, valutazione, serving, monitoraggio. Qui impari a metterli insieme e, soprattutto, a **lasciare fuori quelli che non servono**.

È anche una prova classica dei colloqui per ML Engineer: "Progetta il sistema di raccomandazione di un'app di video", quarantacinque minuti e una lavagna. Non esiste una risposta giusta. Guardano come ragioni.

In questa lezione segui un metodo in otto passi, fai i conti con piccoli calcolatori in Python e lo applichi a due sistemi diversissimi: l'antifrode di una banca e la home page di un'app di video.

## Come funziona

### Otto passi, sempre gli stessi

![Il metodo in otto passi](figures/method.it.svg)

*I primi quattro non hanno bisogno di un modello. Sono anche quelli che si saltano più spesso.*

**1. Obiettivo.** Quale decisione cambia, e chi la prende? "Bloccare le frodi" diventa: "per ogni pagamento scegliere tra far passare e mandare a un controllo umano". Scrivi anche come si misura il successo in euro o in tempo, non in AUC.

**2. Numeri.** Quante richieste al secondo, in quanto tempo, quanti dati. Bastano gli ordini di grandezza.

**3. Dati.** Che cosa sappiamo *nel momento* della decisione? Da dove arrivano le etichette, e con quanto ritardo?

**4. Baseline.** La soluzione più semplice che potrebbe funzionare, meglio se senza modello.

**5. Modello.** Il più semplice che batte la baseline abbastanza da valerne la pena.

**6. Serving.** Batch o tempo reale? Che cosa succede se il servizio non risponde?

**7. Valutazione.** Prima offline, con una divisione per data, poi un A/B test o una prova in shadow.

**8. Monitoraggio.** Che cosa controlli ogni giorno, chi viene avvisato, quando si riaddestra.

### Fare i conti a mente

In un giorno ci sono 86.400 secondi, quindi circa centomila. È l'unico numero da ricordare:

$$
\text{richieste al secondo} = \frac{\text{utenti} \times \text{richieste al giorno}}{86.400} \times \text{picco}
$$

Il **picco** tiene conto del fatto che nessuno distribuisce le visite in modo uniforme: un fattore tra 3 e 10 è una stima ragionevole. Con un milione di richieste al giorno e un picco di 5, sono circa 60 al secondo. Regge anche una macchina modesta.

### Una soglia si sceglie in euro

Ogni pagamento segnalato ha un costo (la persona che controlla) e a volte un danno (il cliente onesto che si arrabbia e cambia banca). Ogni frode trovata fa risparmiare il suo importo.

$$
\text{guadagno} = \text{frodi evitate} - \text{controlli} \times c - \text{clienti onesti fermati} \times p \times V
$$

$c$ è il costo di un controllo, $p$ la probabilità che un cliente onesto se ne vada, $V$ quanto vale quel cliente. Per ogni soglia puoi calcolare il guadagno e scegliere il punto più alto.

### Il tempo a disposizione

L'app della banca concede 100 millisecondi. In quel tempo devi leggere il profilo del cliente, lo storico, il dispositivo, e poi interrogare il modello.

![Dove vanno i millisecondi](figures/budget.it.svg)

*Le letture che non dipendono l'una dall'altra si fanno insieme.*

Si chiama **latency budget**: dividi il tempo totale tra i pezzi, come si fa con i soldi. E ragiona sul **99° percentile**, cioè il tempo che solo una richiesta su cento supera. Una media di 60 ms nasconde le persone che ne aspettano 400.

### Notte o tempo reale?

La domanda giusta non è "quale è più moderno" ma "la decisione dipende da ciò che è successo negli ultimi minuti?". Se no, calcola tutto la notte e salva i risultati in una tabella. Un job notturno che si rompe lo ripari la mattina; un servizio in tempo reale che si rompe sveglia qualcuno.

Esiste una via di mezzo: calcolare su richiesta e tenere il risultato per un'ora in una **cache**, una memoria veloce delle risposte già date.

### Il primo caso, disegnato

![Il sistema antifrode](figures/fraud.it.svg)

*Il giro in basso conta quanto quello in alto: le decisioni di oggi diventano i dati di domani.*

Leggilo da sinistra. Il pagamento arriva all'API e, in parallelo, a Kafka, che aggiorna i conteggi nel feature store. L'API legge le feature e chiede il punteggio. Se supera la soglia, il pagamento va a una persona. Il suo verdetto diventa un'etichetta, e ogni settimana il modello si riaddestra.

## Scriviamo il codice

### Passo 1: gli ordini di grandezza

Due sistemi, tre numeri ciascuno. `peak` è 5, `bytes_each` lo spazio occupato da ogni richiesta registrata.

```python
import math
import numpy as np

def estimate(users, per_day, bytes_each, peak=5, keep_days=365):
    """Orders of magnitude: is it a problem of one machine or of a hundred?"""
    day = users * per_day
    return {"per second": day / 86_400, "at the peak": day / 86_400 * peak,
            "TB per year": day * bytes_each * keep_days / 1e12}

for name, args in {"payments of a small bank": (400_000, 1.5, 500),
                   "home page of a video app": (20_000_000, 8, 4_000)}.items():
    print(name, {k: round(v, 1) for k, v in estimate(*args).items()})
```
```text
payments of a small bank {'per second': 6.9, 'at the peak': 34.7, 'TB per year': 0.1}
home page of a video app {'per second': 1851.9, 'at the peak': 9259.3, 'TB per year': 233.6}
```

La banca riceve 7 pagamenti al secondo, 35 nel momento peggiore: bastano due macchine piccole, e la seconda serve solo se la prima si rompe. In un anno i dati occupano 0,1 TB e stanno in un normale Postgres.

L'app di video arriva a 9.000 richieste al secondo e 234 TB l'anno. Qui sì che servono Spark, una coda, molte macchine. Stesso metodo, risposte opposte. Chi propone lo stesso schema per tutti e due non ha fatto i conti.

### Passo 2: la soglia della banca

Simuliamo 200.000 pagamenti, due frodi su mille, e un modello discreto. Un controllo costa 4 euro; un cliente onesto fermato se ne va nel 2% dei casi, e ne vale 300.

```python
rng = np.random.default_rng(0)
n = 200_000
fraud = rng.random(n) < .002                                # 2 in a thousand
amount = rng.gamma(2, 45, n) * np.where(fraud, 3, 1)
score = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + 3.2 * fraud - 4)))

def yearly(threshold, call=4, annoyed=.02, customer=300):
    """Money compared with doing nothing, for these 200,000 payments."""
    stop = score > threshold
    saved = amount[stop & fraud].sum()
    calls = stop.sum() * call                               # someone checks each one
    lost = (stop & ~fraud).sum() * annoyed * customer       # good customers who leave
    return saved - calls - lost, stop.sum(), (stop & fraud).sum() / fraud.sum()

for t in (.02, .05, .1, .2, .4):
    money, checks, recall = yearly(t)
    print(f"threshold {t:4}: checks {checks:6,}   frauds found {recall:4.0%}   {money:9,.0f} euros")
```
```text
threshold 0.02: checks 91,751   frauds found 100%    -800,940 euros
threshold 0.05: checks 29,445   frauds found  98%    -179,639 euros
threshold  0.1: checks  7,351   frauds found  91%      34,584 euros
threshold  0.2: checks  1,152   frauds found  70%      72,602 euros
threshold  0.4: checks    169   frauds found  35%      38,821 euros
```

![Il guadagno al variare della soglia](figures/money.it.svg)

*A sinistra si disturbano troppi clienti onesti, a destra si lasciano passare troppe frodi.*

Con la soglia a 0,02 trovi tutte le frodi e **perdi 800.000 euro**: 91.751 controlli per fermare poche centinaia di ladri. A 0,2 ne trovi il 70% e guadagni 72.602 euro. Il richiamo più alto non è quasi mai la scelta migliore, e senza i costi non avresti modo di dirlo.

### Passo 3: 600 controlli e basta

Nella realtà l'ufficio ha un numero fisso di persone. Allora non serve una soglia, serve un **ordine**.

```python
print("frauds in all:", fraud.sum())
capacity = 600                                              # checks the office can really do
by_rule = np.argsort(-amount)[:capacity]                    # no machine learning at all
by_model = np.argsort(-score)[:capacity]
by_value = np.argsort(-score * amount)[:capacity]           # expected loss: chance x amount
for name, chosen in (("largest amounts", by_rule), ("model score", by_model),
                     ("score x amount", by_value)):
    print(f"{name:16} frauds {fraud[chosen].sum():3}   money saved "
          f"{amount[chosen][fraud[chosen]].sum():8,.0f} euros")
```
```text
frauds in all: 408
largest amounts  frauds 110   money saved   60,348 euros
model score      frauds 240   money saved   68,793 euros
score x amount   frauds 287   money saved   97,857 euros
```

![Soldi salvati con 600 controlli](figures/queue.it.svg)

*Stesse persone, stesse ore di lavoro.*

La baseline senza modello, controllare gli importi più alti, salva già 60.348 euro. È un'informazione preziosa: può andare online domani. Il punteggio del modello arriva a 68.793, solo il 14% in più. Moltiplicandolo per l'importo si sale a 97.857.

Il salto più grande non viene da un modello migliore, ma da **una moltiplicazione** che tiene conto dell'obiettivo.

### Passo 4: dentro i 100 millisecondi

Ogni pezzo ha un tempo tipico e una coda di casi lenti. Simuliamo centomila richieste.

```python
def response(parts, size=100_000, seed=0):
    """Each step has a typical time and a tail. Steps in the same list run together."""
    r = np.random.default_rng(seed)
    total = np.zeros(size)
    for together in parts:
        total += np.max([r.lognormal(math.log(ms), .5, size) for ms in together], axis=0)
    return np.percentile(total, [50, 99]).round()

print("one after another: ", response([[20], [30], [25], [40]]), "ms (median, 99th percentile)")
print("reads in parallel: ", response([[20, 30, 25], [40]]), "ms")
print("with a lighter model:", response([[20, 30, 25], [12]]), "ms")
```
```text
one after another:  [125. 237.] ms (median, 99th percentile)
reads in parallel:  [ 82. 182.] ms
with a lighter model: [ 52. 118.] ms
```

In fila, il tempo mediano è 125 ms: fuori budget già in un caso su due. Con le letture in parallelo scende a 82, ma il 99° percentile è ancora 182. Con un modello più leggero si arriva a 52 e 118.

Restano fuori alcune richieste su cento. La soluzione non è inseguirle una per una, ma **decidere prima che cosa fare**: dopo 100 ms si applica la regola semplice, "blocca se supera i 500 euro", e si va avanti. Si chiama **fallback**.

### Passo 5: due milioni di video

Secondo caso. Il modello accurato impiega mezzo millisecondo per video, il prodotto scalare delle due torri un venticinquemillesimo di quel tempo. `quick` è l'opinione del modello leggero, `true` quella del modello pesante, che è simile ma non uguale.

```python
items, budget_ms = 2_000_000, 100
heavy, light = .5, .00002                                   # ms per item: big model, dot product
print(f"big model on everything: {items * heavy / 1000:,.0f} seconds")
quick = rng.normal(size=items)                              # the opinion of the light model
true = quick + rng.normal(0, .5, items)                     # what the big one would say
best = np.argpartition(-true, 50)[:50]                      # the 50 films we would like to show
for keep in (100, 500, 2000):
    ms = items * light + keep * heavy / 16                  # 16 at a time on the machine
    passed = quick >= np.partition(quick, -keep)[-keep]     # the first cut
    print(f"keep {keep:5}: {ms:5.0f} ms {'ok ' if ms <= budget_ms else 'too slow'}"
          f"  best 50 still in the race {passed[best].mean():.0%}")
```
```text
big model on everything: 1,000 seconds
keep   100:    43 ms ok   best 50 still in the race 48%
keep   500:    56 ms ok   best 50 still in the race 70%
keep  2000:   102 ms too slow  best 50 still in the race 90%
```

![Quanti candidati passare](figures/funnel.it.svg)

*Un compromesso tra tempo e buoni video persi per strada.*

Il modello accurato su tutto richiederebbe 1.000 secondi a persona. Con l'imbuto della lezione sulle raccomandazioni si sta in pochi millisecondi, ma si perde qualcosa: con 100 candidati passa solo il 48% dei video migliori, con 500 il 70%. Con 2.000 si arriva al 90% e si sfora di poco il budget.

Da qui nasce una discussione concreta: 1.500 candidati? Un modello più veloce del 10%? Un primo stadio più accurato? Sono scelte che si fanno con questa tabella davanti.

### Passo 6: la notte, la richiesta, la cache

Un milione di utenti. Quante previsioni servono?

```python
popularity = 1 / np.arange(1, 1_000_001) ** 0.9             # who asks: a few people very often
popularity /= popularity.sum()
for days_active, name in ((.05, "5% of the users come back each day"), (.6, "60% come back")):
    users = 1_000_000
    batch = users                                           # one prediction per user, every night
    online = users * days_active * 3                        # three visits each
    print(f"{name}: nightly {batch:,} predictions, on request {online:,.0f}")
hits = {k: popularity[:k].sum() for k in (1_000, 50_000)}
print("a cache with the most requested:", {k: f"{v:.0%}" for k, v in hits.items()})
```
```text
5% of the users come back each day: nightly 1,000,000 predictions, on request 150,000
60% come back: nightly 1,000,000 predictions, on request 1,800,000
a cache with the most requested: {1000: '35%', 50000: '66%'}
```

Se ogni giorno torna il 5% degli utenti, il calcolo notturno prepara un milione di liste e 950.000 non le guarda nessuno. Conviene calcolare su richiesta. Se torna il 60%, con tre visite a testa, la notte costa meno.

La cache funziona perché le richieste sono concentrate: i mille elementi più richiesti, lo 0,1% del totale, fanno il 35% del traffico. Con 50.000 si copre il 66%.

### Passo 7: scegliere con i colleghi

Tre soluzioni, quattro criteri, voti da 1 a 5 dati dal gruppo. I pesi cambiano a seconda dell'azienda.

```python
options = {                                                 # marks from 1 to 5, given by the team
    "rules only":            {"value": 2, "time": 5, "cost": 5, "risk": 4},
    "batch model, nightly":  {"value": 3, "time": 4, "cost": 4, "risk": 4},
    "real-time model":       {"value": 5, "time": 2, "cost": 2, "risk": 3}}
for name, weights in {"startup, 3 people": {"value": 2, "time": 4, "cost": 3, "risk": 1},
                      "bank with a team": {"value": 5, "time": 1, "cost": 1, "risk": 3}}.items():
    marks = {o: sum(v[k] * w for k, w in weights.items()) / sum(weights.values())
             for o, v in options.items()}
    print(name, "->", max(marks, key=marks.get), {k: round(v, 1) for k, v in marks.items()})
```
```text
startup, 3 people -> rules only {'rules only': 4.3, 'batch model, nightly': 3.8, 'real-time model': 2.7}
bank with a team -> real-time model {'rules only': 3.2, 'batch model, nightly': 3.5, 'real-time model': 3.8}
```

Per una startup di tre persone vincono le regole, per una banca con una squadra il modello in tempo reale. Le soluzioni sono le stesse, cambiano le priorità.

I numeri non decidono al posto tuo, e con pesi appena diversi il risultato può ribaltarsi. Servono a far uscire allo scoperto i disaccordi: se qualcuno dà 5 al rischio e un altro 1, è di quello che dovete parlare.

Per eseguirlo: `python learn.py run 58`.

## In produzione

### Il documento di progetto

Prima di scrivere codice, scrivi due pagine e falle leggere. Questo schema funziona quasi sempre:

```markdown
# Fraud check on card payments

Goal        Reduce fraud losses (today: about X euros a month). Not a goal: replacing the office.
Decision    For each payment: let it through, or send it to a person (600 checks available).
Success     Money saved, minus checks. Honest customers stopped: no more than 0.5%.
Numbers     35 payments/s at the peak. Answer within 100 ms (99th percentile).
Data        Payments (Postgres), counts of the last 10 minutes (streaming). Labels: 30-60 days late.
Baseline    The largest amounts first. Online by week 2.
Model       Gradient boosting. Order by score x amount.
If it fails After 100 ms: the simple rule. The payment never waits.
Evaluation  Split by date. Then 4 weeks in shadow, then 10% of the payments.
Monitoring  Share flagged per hour, age of the features, precision when the labels arrive.
Risks       Customers of some areas stopped more often: measure it. The thieves adapt.
Open points Who answers on Sunday?
```

La riga **"Not a goal"** evita metà delle discussioni future. "Open points" dice onestamente che cosa non sai ancora.

### Le etichette in ritardo

Un cliente si accorge di una frode dopo settimane. Se oggi addestri sui pagamenti di ieri, le frodi non ancora denunciate compaiono come pagamenti buoni, e il modello impara che vanno bene. Hai due possibilità: lasciare fuori gli ultimi 60 giorni, oppure tenerli sapendo che le etichette sono incomplete.

C'è un problema più sottile. Dei pagamenti che **blocchi** non saprai mai con certezza se erano frodi. Una piccola quota casuale lasciata passare, su importi bassi, è un modo costoso ma onesto di continuare a imparare. È l'esplorazione della lezione sulle raccomandazioni.

### In che ordine costruire

| Settimana | Che cosa c'è online |
|---|---|
| 1-2 | La regola semplice, con i log di ogni decisione |
| 3-5 | Il primo modello in shadow: decide ancora la regola |
| 6-7 | Il modello decide sul 10% dei pagamenti |
| 8 | Tutto il traffico, con la regola pronta come fallback |
| Dopo | Feature in tempo reale, se le misure dicono che valgono la spesa |

I tempi sono un esempio. L'importante è che **ogni fase lasci qualcosa che funziona**, e che la parte più rischiosa, il collegamento con i sistemi della banca, si affronti subito e non alla fine.

### Il colloquio

Quarantacinque minuti passano in fretta. Una divisione che funziona:

1. **Cinque minuti di domande.** Chi usa il sistema? Quale decisione? Quanti utenti? C'è già qualcosa? Quasi tutti hanno fretta e le saltano.
2. **Cinque minuti di numeri**, ad alta voce.
3. **Dieci minuti sullo schema completo**, anche rozzo, da un capo all'altro.
4. **Quindici minuti su due punti** scelti da te o da chi ti intervista: le feature, il retrieval, le etichette.
5. **Dieci minuti su che cosa può andare storto**: valutazione, drift, fallback, equità.

Le frasi che fanno la differenza sono quelle con un compromesso dentro: "Partirei con il batch perché la decisione è giornaliera; se scoprissimo che la freschezza conta, passerei al tempo reale, e il prezzo sarebbe un servizio da sorvegliare". Se non sai una cosa, dillo e spiega come la scopriresti.

## Errori tipici

**Partire dal modello.** "Userei un transformer" detto nel primo minuto. Senza la decisione, i numeri e i dati, nessuno può dire se è una buona idea, nemmeno tu.

**Costruire per un traffico immaginario.** Kafka, Kubernetes e un feature store per 7 richieste al secondo. Ogni pezzo in più va aggiornato, pagato e riparato di notte.

**Usare un dato che non c'è ancora.** Il verdetto dell'ufficio antifrode è una feature perfetta, e arriva due giorni dopo. Per ogni feature chiediti: a che ora la conosco?

**Dimenticare che cosa succede quando si rompe.** Il servizio cadrà. Se nessuno ha deciso che cosa fare, lo deciderà un messaggio di errore.

**Promettere una precisione.** "Arriveremo al 95%" prima di aver visto i dati. Prometti piuttosto una data per la baseline e una per la prima misura.

**Nessun proprietario.** Il progetto va online, chi l'ha scritto cambia lavoro, e sei mesi dopo nessuno sa come riaddestrare. Il nome di chi se ne occupa fa parte del progetto.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| System design | Decidere come i pezzi di un sistema stanno insieme, prima di costruirli |
| Ordine di grandezza | Una stima a potenze di dieci: 10, 100, 1.000 |
| Picco | Quanto il momento peggiore supera la media |
| Valore atteso | Probabilità per conseguenza: quanto vale in media una scelta |
| Latency budget | Il tempo totale diviso tra i pezzi del sistema |
| 99° percentile | Il tempo che solo una richiesta su cento supera |
| Fallback | Che cosa si fa quando il pezzo principale non risponde |
| Cache | Una memoria veloce delle risposte già calcolate |
| Shadow | Il modello nuovo lavora sul traffico vero, senza decidere |
| Etichetta in ritardo | Una risposta giusta che si conosce solo dopo giorni o mesi |
| Documento di progetto | Due pagine con obiettivo, numeri, scelte e rischi |
| Compromesso | Una scelta in cui migliorare una cosa ne peggiora un'altra |

## Esercizio: Tre conti per un progetto vero

I calcoli che fanno la differenza tra un disegno alla lavagna e un sistema che regge.

- **`machines`** stima quante macchine servono nel momento peggiore, più quelle di riserva. *Suggerimento: arrotonda per eccesso, e solo alla fine.*
- **`best_threshold`** trova la soglia che fa guadagnare di più, provando tutti i punteggi presenti nei dati. *Suggerimento: ordina dal punteggio più alto e usa `np.cumsum`: ogni posizione ti dà il guadagno di chi ferma tutto fin lì. Attenzione ai punteggi uguali: si fermano tutti insieme o nessuno.*
- **`decide`** risponde sempre entro il tempo dato. Le letture partono insieme; se una è lenta o si rompe, decide la regola semplice. *Suggerimento: `asyncio.TaskGroup` avvia le letture e, se una fallisce, ferma le altre. `asyncio.wait_for` mette il limite di tempo a tutto il lavoro, modello compreso.*

I test controllano anche che nessuna lettura resti in sospeso dopo la risposta.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 58
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un'app ha 3 milioni di utenti al giorno, 4 richieste ciascuno e un picco di 6. Quante richieste al secondo? Se una macchina ne regge 200, quante macchine servono, contandone una di riserva? *Suggerimento: usa centomila secondi al giorno e poi confronta con il conto esatto.*
2. **Sposta i costi.** Nel passo 2 porta il costo di un controllo a 20 euro e poi a 50 centesimi. Dove si sposta la soglia migliore, e perché? *Suggerimento: `yearly` ha già il parametro `call`.*
3. **Il documento.** Scrivi le due pagine per uno di questi: prevedere quali piatti finiranno in un ristorante, smistare le email di un comune, avvisare chi sta per lasciare una palestra. *Suggerimento: comincia dalla riga "Decision". Se non riesci a scriverla, il progetto non è pronto.*
4. **Quarantacinque minuti.** Con un amico e un cronometro progettate la ricerca di un negozio online, seguendo la divisione qui sopra. Poi scambiatevi i ruoli. *Suggerimento: chi fa l'intervista chiede spesso "e se i dati arrivassero in ritardo?".*

**Hai finito quando** il tuo documento contiene una decisione, almeno quattro numeri, una baseline che può andare online in due settimane e una riga che dice che cosa succede quando il modello non risponde.

## Mettiti alla prova

**1. «Vogliamo un modello per le frodi.» Qual è la prima domanda da fare?**

- **A.** Quale algoritmo preferite?
- **B.** Quante GPU avete?
- **C.** Che cosa succede quando il modello segnala un pagamento?

<details>
<summary>Risposta</summary>

**C.** Un modello serve a prendere una decisione. Se non sai quale, non puoi scegliere né la metrica né la soglia.

</details>

**2. L'ufficio può controllare 600 pagamenti. In che ordine li metti?**

- **A.** Per importo
- **B.** Per probabilità di frode
- **C.** Per probabilità × importo

<details>
<summary>Risposta</summary>

**C.** È la perdita attesa. Nella lezione salva 97.857 euro contro i 68.793 del solo punteggio.

</details>

**3. Tre letture da 20, 30 e 25 ms, poi il modello da 40 ms. Quanto risparmi facendo le letture in parallelo?**

- **A.** Niente
- **B.** 45 ms
- **C.** 75 ms

<details>
<summary>Risposta</summary>

**B.** In fila sono 75 ms, insieme si aspetta solo la più lenta, 30. Il modello resta fuori dal conto.

</details>

**4. Quando conviene calcolare le previsioni ogni notte invece che su richiesta?**

- **A.** Quando la decisione non dipende da ciò che è successo negli ultimi minuti
- **B.** Quando il modello è una rete neurale
- **C.** Mai, il tempo reale è sempre meglio

<details>
<summary>Risposta</summary>

**A.** Il batch è più semplice, costa meno e si ripara con calma. Il tempo reale si usa quando la freschezza cambia la decisione.

</details>

**5. Perché cominciare da una baseline senza machine learning?**

- **A.** Perché i modelli sono vietati nelle banche
- **B.** Perché va online subito e dice quanto vale davvero il modello
- **C.** Perché è sempre più precisa

<details>
<summary>Risposta</summary>

**B.** Una regola semplice costruisce dati, strumenti e fiducia. E se il modello la batte di poco, forse non serve.

</details>

## Per approfondire

- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)
- [Google Cloud: MLOps, continuous delivery and automation pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)

---

[← 57. Affidabilità: promesse misurabili, carico e incidenti](../57-reliability-slo/README.it.md) &nbsp;·&nbsp; [59. Guidare un progetto tecnico: decidere, scrivere, far crescere →](../59-technical-leadership/README.it.md)
