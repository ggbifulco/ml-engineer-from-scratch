[ML Engineer from scratch](../../../README.it.md) / [Dal modello alla produzione](../README.it.md)

# Training-serving skew: quando il modello vede dati diversi

Nel notebook il modello è ottimo, in produzione sbaglia. Il modello è lo stesso: sono cambiati i numeri che riceve. Impari da dove nascono le differenze e come scoprirle in un giorno.

[English](README.md) · Italiano &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/08-from-model-to-production/42-training-serving-skew/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/training-serving-skew)

## A cosa serve

Un modello antifrode blocca l'82% delle frodi, nelle prove. Lo metti in produzione. Dopo una settimana ne ha bloccate **zero**. Nessun errore, nessun messaggio, il servizio risponde in pochi millisecondi.

Il modello è lo stesso file. Che cosa è cambiato? I numeri che riceve. Nel training qualcuno divideva l'importo del pagamento per la spesa abituale del cliente. Nell'app, un'altra persona ha scritto la stessa divisione, ma la spesa abituale era salvata in **centesimi**.

Si chiama **training-serving skew**: la stessa informazione calcolata in due modi diversi, uno durante il training e uno durante l'uso (*serving*). È tra i guasti più comuni del machine learning in produzione, e tra i più difficili da vedere, perché ogni pezzo preso da solo funziona.

In questa lezione vedrai le quattro cause principali, una alla volta:

- una formula riscritta con una piccola differenza;
- un valore preso dal futuro;
- un'informazione che in quel momento non era ancora arrivata;
- un dato vecchio di qualche ora.

Poi costruirai il controllo che le scopre tutte.

## Come funziona

### Due strade per lo stesso numero

![Due strade per calcolare la stessa feature](figures/roads.it.svg)

*Se i due numeri sono diversi, il modello ragiona su un cliente che non esiste.*

Perché esistono due strade? Perché i bisogni sono diversi. Il training lavora su milioni di righe insieme, di notte, con una query su un archivio. L'app lavora su un cliente alla volta, in pochi millisecondi, spesso in un altro linguaggio. Due squadre, due programmi, una sola definizione, tenuta nella testa di qualcuno.

Chiamiamo $x_{\text{train}}$ e $x_{\text{serve}}$ i valori calcolati sulle due strade per lo stesso cliente nello stesso momento. Quello che vogliamo si chiama **parità**:

$$
\left| x_{\text{train}} - x_{\text{serve}} \right| \le \varepsilon
$$

$\varepsilon$ (epsilon) è una tolleranza minuscola, per gli arrotondamenti del computer.

### Perché le metriche non se ne accorgono

Il nostro modello usa il logaritmo del rapporto tra importo e spesa abituale. Se il denominatore è 100 volte più grande,

$$
\ln \frac{a}{100 \, m} = \ln \frac{a}{m} - \ln 100 \approx \ln \frac{a}{m} - 4{,}6
$$

dove $a$ è l'importo e $m$ la spesa abituale. Tutti i valori scendono della **stessa** quantità. L'ordine tra i clienti non cambia, quindi l'AUC, che guarda solo l'ordine, resta identica. Ma la soglia per bloccare è un numero fisso, e adesso nessuno la raggiunge.

![I valori spostati rispetto alla soglia](figures/moved.it.svg)

*La forma è la stessa, la posizione no.*

### Il valore giusto, al momento giusto

Il fido di Ada era 1.000 euro a gennaio, 2.000 da febbraio, 9.000 da metà marzo. Per insegnare al modello che cosa è successo con un pagamento del 1° marzo serve il fido **di quel giorno**.

![Il fido va letto nel giorno del pagamento](figures/pointintime.it.svg)

*La tabella dei clienti dice 9.000. Il 1° marzo però il valore era 2.000.*

La maggior parte delle tabelle aziendali conserva solo l'ultimo valore. Se unisci i pagamenti di marzo alla tabella di oggi, dai al modello un'informazione dal futuro. L'unione corretta si chiama **point-in-time join**: per ogni evento, l'ultimo valore conosciuto **prima** di quel momento.

### Avvenuto non vuol dire saputo

C'è una trappola più sottile. Un bonifico fatto il 3 marzo può comparire nei nostri archivi il 5. Il 4 marzo l'app non lo conosceva.

![Quando è successo e quando l'abbiamo saputo](figures/known.it.svg)

*Contando i bonifici per data in cui sono avvenuti, il training usa informazioni che l'app non poteva avere.*

Servono quindi **due date** per ogni riga: quando è successo e quando l'abbiamo registrato. Il training deve usare la seconda.

### Dati che invecchiano

Alcune feature si calcolano una volta al giorno. Alle 23 l'app usa un valore di 23 ore prima.

![Un valore calcolato a mezzanotte](figures/nightly.it.svg)

*La linea gialla è una fotografia scattata a mezzanotte, la blu è la realtà.*

Non è un errore, è una scelta di costo. L'errore è addestrare il modello sulla linea blu e poi dargli la gialla: ha imparato a fidarsi di un dato freschissimo, e si fiderà allo stesso modo di uno vecchio.

### Skew o drift?

| | Skew | Drift |
|---|---|---|
| Che cosa cambia | Il modo di calcolare | Il mondo |
| Quando | Dal primo giorno | Col passare del tempo |
| Come si scopre | Confrontando i due calcoli sullo stesso cliente | Confrontando i clienti di oggi con quelli di ieri |
| Rimedio | Correggere il codice | Riaddestrare |

Riaddestrare un modello che soffre di skew non serve a niente: i dati del training sono già giusti. Il drift lo vedrai nella lezione sul monitoraggio.

## Scriviamo il codice

### Passo 1: euro e centesimi

Creiamo 8.000 pagamenti. In una frode l'importo è di solito il triplo della spesa abituale del cliente. La stessa feature viene calcolata in due modi.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

n = 8000
usual = rng.lognormal(3.5, 0.8, n)                         # what each customer normally spends
fraud = (rng.random(n) < 0.1).astype(int)
amount = usual * rng.lognormal(0, 0.4, n) * np.where(fraud, 3, 1)

def in_training(amount, usual): return np.log(amount / usual)
def in_the_app(amount, usual): return np.log(amount / (usual * 100))   # someone stored cents

half = n // 2
model = LogisticRegression().fit(in_training(amount, usual)[:half, None], fraud[:half])
for name, feature in {"as in training": in_training, "as in the app": in_the_app}.items():
    p = model.predict_proba(feature(amount, usual)[half:, None])[:, 1]
    print(f"{name}: AUC {roc_auc_score(fraud[half:], p):.3f}, "
          f"frauds blocked {(p[fraud[half:] == 1] > 0.3).mean():.0%}")
```
```text
as in training: AUC 0.976, frauds blocked 82%
as in the app: AUC 0.976, frauds blocked 0%
```

AUC identica, 0,976, e frodi bloccate dall'82% a **zero**. Se il monitoraggio guardasse solo l'AUC, sarebbe tutto verde.

`[:half, None]` prende la prima metà dei valori e li mette in colonna, come vuole scikit-learn. `0.3` è la soglia oltre la quale il pagamento viene bloccato.

### Passo 2: il fido di quel giorno

`history` conserva ogni cambiamento con la sua data. `pd.merge_asof` fa il point-in-time join: per ogni evento cerca l'ultima riga precedente dello stesso utente.

```python
history = pd.DataFrame({                                   # how the credit limit changed
    "user": ["Ada", "Ada", "Ada", "Leo"],
    "limit": [1000, 2000, 9000, 500],
    "known_at": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-15", "2026-01-10"])})
events = pd.DataFrame({
    "user": ["Ada", "Ada", "Leo", "Leo"],
    "at": pd.to_datetime(["2026-01-20", "2026-03-01", "2026-01-05", "2026-03-01"])})

today = history.groupby("user")["limit"].last()
right = pd.merge_asof(events.sort_values("at"), history.sort_values("known_at"),
                      left_on="at", right_on="known_at", by="user")
right["today's value"] = right["user"].map(today)
print(right[["user", "at", "limit", "today's value"]].to_string(index=False))
```
```text
user         at  limit  today's value
 Leo 2026-01-05    NaN            500
 Ada 2026-01-20 1000.0           9000
 Ada 2026-03-01 2000.0           9000
 Leo 2026-03-01  500.0            500
```

Confronta le ultime due colonne. Per Ada, a gennaio, il valore giusto è 1.000 e la tabella di oggi dice 9.000. Leo il 5 gennaio non aveva ancora un fido: `NaN`, e così deve restare. Riempirlo con 500 sarebbe inventare.

Due dettagli pratici: `merge_asof` vuole le tabelle ordinate per data, e un valore registrato **nello stesso istante** dell'evento viene accettato. Se il fido viene aggiornato proprio a causa dell'evento, usa `allow_exact_matches=False`.

### Passo 3: le due date

Tre bonifici, ognuno con il giorno in cui è avvenuto e quello in cui è entrato nei nostri archivi.

```python
transfers = pd.DataFrame({
    "happened": pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04"]),
    "loaded": pd.to_datetime(["2026-03-02", "2026-03-05", "2026-03-06"]),   # when we got to know
    "euros": [100, 700, 50]})
now = pd.Timestamp("2026-03-04 12:00")
print("by date of the event:", transfers.loc[transfers["happened"] <= now, "euros"].sum())
print("by what we knew:     ", transfers.loc[transfers["loaded"] <= now, "euros"].sum())
```
```text
by date of the event: 850
by what we knew:      100
```

850 euro contro 100. Il 4 marzo a mezzogiorno l'app vedeva solo il primo bonifico. Un modello addestrato con 850 impara da un'app che non esiste.

### Passo 4: fresco in casa, vecchio in viaggio

2.000 giorni di un negozio, ora per ora. La feature dice quanto è affollato, l'obiettivo è prevedere se un prodotto si esaurisce. Tre situazioni: tutto fresco (il notebook), training fresco e uso con il dato di mezzanotte (l'errore), dato di mezzanotte in entrambi (il modo onesto).

```python
hours = 24 * 2000                                          # 2,000 days of a shop, hour by hour
level = np.zeros(hours)                                    # how busy it is, compared with usual
for h in range(1, hours):
    level[h] = 0.95 * level[h - 1] + rng.normal(0, 0.31)   # it changes within a day
sold_out = (rng.random(hours) < 1 / (1 + np.exp(-2 * level))).astype(int)
fresh = level                                              # what the notebook sees
nightly = level[(np.arange(hours) // 24) * 24]             # what the app sees: frozen at midnight

cut = 24 * 1200
def result(train_on, use):
    m = LogisticRegression().fit(train_on[:cut, None], sold_out[:cut])
    p, truth = m.predict_proba(use[cut:, None])[:, 1], sold_out[cut:]
    sure = p > np.quantile(p, 0.8)                         # the fifth with the highest risk
    return roc_auc_score(truth, p), p[sure].mean(), truth[sure].mean()

print("training  use       AUC    it says  it happens")
for train_name, train_on, use_name, use in (("fresh", fresh, "fresh", fresh),
                                            ("fresh", fresh, "nightly", nightly),
                                            ("nightly", nightly, "nightly", nightly)):
    auc, says, happens = result(train_on, use)
    print(f"{train_name:8s}  {use_name:8s}  {auc:.2f}  {says:7.0%}  {happens:10.0%}")
```
```text
training  use       AUC    it says  it happens
fresh     fresh     0.86      92%         93%
fresh     nightly   0.72      93%         79%
nightly   nightly   0.72      76%         79%
```

"It says" è la probabilità media che il modello dichiara nel quinto dei casi più a rischio, "it happens" quello che succede davvero.

- Nel notebook AUC 0,86 e previsioni corrette: 92% dichiarato, 93% reale.
- Nell'app con il dato vecchio l'AUC scende a 0,72 e il modello **esagera**: dice 93%, succede il 79%.
- Addestrato sul dato vecchio, l'AUC resta 0,72, perché l'informazione quella è. Ma ora dice 76% e succede 79%: ha imparato a essere prudente.

L'onestà ha due vantaggi: probabilità affidabili, e un numero vero da comunicare **prima** del rilascio. Se 0,72 non basta, ora sai che vale la pena pagare per un dato più fresco.

### Passo 5: una sola definizione

La cura più efficace è una funzione sola, usata dalla query notturna e dall'app.

```python
def spend_ratio(amount, average):                          # one definition, used by everybody
    """Payment divided by the customer's usual spend. No history: 1, a neutral value."""
    if average is None or not average > 0:                 # None, 0 and NaN all end here
        return 1.0
    return round(amount / average, 4)

table = pd.DataFrame({"amount": [200, 30, 50], "average": [20, 60, np.nan]})
table["ratio"] = [spend_ratio(a, m) for a, m in zip(table["amount"], table["average"])]
print(table)                                               # the night job, on the whole table
print("the app, one customer:", spend_ratio(200, 20), spend_ratio(50, None))
```
```text
   amount  average  ratio
0     200     20.0   10.0
1      30     60.0    0.5
2      50      NaN    1.0
the app, one customer: 10.0 1.0
```

Il caso dei clienti senza storia è deciso **una volta**, dentro la funzione, con una riga di spiegazione. È proprio lì che nascono la maggior parte delle differenze: non nella formula, ma nei casi strani.

`not average > 0` sembra contorto, ma è voluto: con `NaN` qualsiasi confronto è falso, quindi questa forma prende insieme zero, negativi e valori mancanti.

### Passo 6: confrontare i due mondi

A volte la seconda copia esiste già, scritta da altri. `rewritten` ha due differenze: restituisce 0 invece di 1 quando manca la storia, e in Francia tronca i decimali. Per scoprirlo l'app **registra** il valore che ha usato, e noi lo ricalcoliamo.

```python
def rewritten(amount, average, country):                   # what another team wrote in the app
    if not average: return 0.0                             # 1. another value for new customers
    ratio = amount / average
    return float(int(ratio)) if country == "FR" else ratio # 2. a rounding, in one country

log = []                                                   # what the app really used
for i in range(3000):
    paid, country = float(rng.gamma(2, 40)), rng.choice(["IT", "FR", "DE"])
    average = None if rng.random() < 0.08 else float(rng.gamma(4, 20))
    log.append({"id": i, "amount": paid, "average": average, "country": country,
                "online": rewritten(paid, average, country)})
log = pd.DataFrame(log)
log["offline"] = [spend_ratio(a, None if pd.isna(m) else m)
                  for a, m in zip(log["amount"], log["average"])]
log["different"] = (log["online"] - log["offline"]).abs() > 1e-3
print(f"different: {log['different'].mean():.1%} of the requests")
```
```text
different: 37.7% of the requests
```

Il 38% delle richieste riceve un numero diverso da quello del training. Sappiamo che c'è un problema, non ancora dove.

### Passo 7: trovare il colpevole

Si divide per gruppi, si guarda dove le differenze si concentrano e si legge un esempio per tipo.

```python
log["history"] = np.where(log["average"].isna(), "new customer", "known")
print(log.groupby(["country", "history"])["different"].mean().unstack().map("{:.0%}".format))
example = log[log["different"]].groupby("history").first()
print(example[["country", "amount", "average", "online", "offline"]].round(2).to_string())
```
```text
history known new customer
country
DE         0%         100%
FR       100%         100%
IT         0%         100%
             country  amount  average  online  offline
history
known             FR   18.15    57.34     0.0     0.32
new customer      FR   46.14      NaN     0.0     1.00
```

![Le differenze per paese e tipo di cliente](figures/parity.it.svg)

*Una riga tutta rossa e una colonna tutta rossa: due errori separati.*

La tabella parla da sola. Tutti i clienti nuovi, in ogni paese: un errore nel trattare chi non ha storia. Tutta la Francia, anche con clienti noti: un errore solo francese. I due esempi confermano: 0,0 al posto di 1,0, e 0,0 al posto di 0,32.

Senza la divisione per gruppi avresti cercato **una** causa per il 38%, e non l'avresti trovata.

Per eseguirlo: `python learn.py run 42`.

## In produzione

### Tre strategie

| Strategia | Come funziona | Quando |
|---|---|---|
| **Registra e addestra** | L'app salva le feature che usa, e il training legge quelle | La più sicura. Però devi aspettare di avere abbastanza dati |
| **Codice comune** | Una libreria sola, importata dai due programmi | Stesso linguaggio nelle due strade |
| **Feature store** | Un sistema che calcola, conserva e distribuisce le feature | Molti modelli e molte squadre |

La prima merita attenzione: se il training usa esattamente ciò che l'app ha visto, lo skew **non può** esistere. Comincia a registrare dal primo giorno, anche se per ora non ti serve.

### Che cosa fa un feature store

Un **feature store** come Feast tiene due copie degli stessi valori: un archivio storico per il training, con il point-in-time join già pronto, e un database veloce per l'app. Tu scrivi la definizione una volta:

```python
names = ["payments:spend_ratio", "payments:count_24h"]

# training: for each event, the value known at that moment
training = store.get_historical_features(entity_df=events, features=names).to_df()

# the app: the latest value, in a few milliseconds
now = store.get_online_features(features=names, entity_rows=[{"customer": 42}]).to_dict()
```

Risolve problemi veri, ma è un sistema in più da gestire. Con un modello e cinque feature basta una funzione comune.

### Il controllo quotidiano

Mettilo tra i lavori della notte:

1. prendi 1.000 richieste del giorno prima, con le feature registrate dall'app;
2. ricalcola le stesse feature con il codice del training, usando i dati **conosciuti in quel momento**;
3. conta le differenze per ogni feature e per i gruppi principali;
4. avvisa se superano una soglia, per esempio lo 0,1%.

Prima di un rilascio fai lo stesso con la versione in ombra della lezione precedente: è il momento in cui correggere costa meno.

### Chi decide che cosa vuol dire "attivo"

Molte differenze non nascono dal codice, ma dalle parole. "Cliente attivo" per il marketing vuol dire una visita in 90 giorni, per la contabilità un pagamento in 30. Tieni un elenco delle feature con definizione, unità di misura, frequenza di aggiornamento, comportamento quando il dato manca e una persona responsabile. Un documento di una pagina evita settimane di ricerche.

## Errori tipici

**Confronti le medie invece delle singole righe.** Le due medie possono coincidere mentre i valori sono scambiati tra i clienti. La parità si verifica riga per riga.

**Ricalcoli con i dati di oggi.** Il controllo segnala differenze ovunque, perché nel frattempo i dati sono cambiati. Usa la data della richiesta, con il point-in-time join.

**Fusi orari.** Il training usa l'ora UTC, l'app l'ora italiana. La feature "ora del giorno" è sbagliata di una o due ore, e intorno a mezzanotte cambia anche il giorno. Salva tutto in UTC e converti solo quando serve.

**Categorie scritte in modo diverso.** "IT", "it", "Italia". Il modello considera sconosciute le ultime due. Normalizza nello stesso punto per tutti.

**Una libreria aggiornata da una parte sola.** Una versione nuova arrotonda o divide le parole in modo diverso. Stesse versioni nel training e nel servizio, bloccate in un file.

**Correggi l'app senza riaddestrare.** Se l'errore stava nel training, il modello ha imparato numeri sbagliati. Correggi, riaddestra e rilascia le due cose insieme.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Training-serving skew | La stessa feature con valori diversi in training e durante l'uso |
| Serving | Il momento in cui il modello viene usato davvero |
| Parità | I due calcoli danno lo stesso numero sullo stesso cliente |
| Point-in-time join | Unire a ogni evento il valore conosciuto in quel momento |
| Data dell'evento | Quando una cosa è successa |
| Data di registrazione | Quando è entrata nei nostri archivi |
| Dato stantio (stale) | Un valore calcolato tempo fa e non ancora aggiornato |
| Feature store | Un sistema che calcola le feature una volta e le dà a tutti |
| Drift | Il mondo che cambia col tempo: è un altro problema |

## Esercizio: Differenze tra offline e online, con la causa

"Il 2% delle righe è diverso" non dice a nessuno che cosa correggere. Qui il confronto indica anche la causa più probabile.

- **`difference`** confronta due valori della stessa feature, uno calcolato per il training e uno in produzione. Restituisce `None` se coincidono, altrimenti una parola: `"missing"` se ne manca uno solo, `"scale"` se uno è l'altro moltiplicato o diviso per 10, 100, 1000, 60 o 3600 (euro e centesimi, ore e secondi), `"rounding"` se differiscono di meno dell'1%, `"value"` in tutti gli altri casi. *Suggerimento: controlla in quest'ordine e usa `math.isclose` con `rel_tol=1e-6`. Ricorda che `NaN` non è uguale nemmeno a se stesso.*
- **`parity_report`** fa il confronto su tutte le righe e, per ogni feature, dice quante ne ha confrontate, quante sono diverse, la causa più frequente e il codice della prima riga sbagliata, da cui cominciare a indagare. *Suggerimento: salta le righe e le feature che esistono da una parte sola.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 42
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Il saldo di un cliente: 100 dal 1° gennaio, 300 dal 10, 50 dal 20. Quale valore usi per eventi del 9, del 10 e del 25 gennaio? *Suggerimento: 100, 300 (se l'aggiornamento è avvenuto prima dell'evento) e 50.*
2. **Un ritardo.** Nel passo 2 aggiungi a `history` una colonna `loaded_at`, due giorni dopo `known_at`, e rifai l'unione con quella. Quali righe cambiano? *Suggerimento: basta cambiare `right_on` e l'ordinamento.*
3. **Una terza differenza.** Aggiungi a `rewritten` un errore che colpisce solo gli importi sopra 150 euro. Con quale divisione in gruppi lo trovi? *Suggerimento: `pd.cut(log["amount"], [0, 50, 150, 1000])`.*
4. **Quanto fresco?** Nel passo 4 calcola il dato ogni 6 ore invece di 24. Quanto migliora l'AUC? *Suggerimento: sostituisci entrambi i 24 della riga `nightly` con 6.*

**Hai finito quando** hai un controllo che, dato il registro di un'app, dice per ogni feature quante righe differiscono, in quali gruppi, con un esempio, e trova un errore che un'altra persona ha nascosto di proposito.

## Mettiti alla prova

**1. Che cos'è il training-serving skew?**

- **A.** Il mondo che cambia nel tempo
- **B.** Un modello troppo grande per il server
- **C.** La stessa feature calcolata in modo diverso durante il training e durante l'uso

<details>
<summary>Risposta</summary>

**C.** Il mondo che cambia si chiama drift. Qui il cliente è lo stesso, ma due programmi gli assegnano numeri diversi.

</details>

**2. Prepari i dati di training per un pagamento del 1° marzo. Quale fido del cliente usi?**

- **A.** Quello conosciuto il 1° marzo
- **B.** Quello di oggi, più aggiornato
- **C.** La media dell'anno

<details>
<summary>Risposta</summary>

**A.** Il valore di oggi contiene il futuro: magari il fido è stato alzato proprio perché quel pagamento è andato bene.

</details>

**3. L'app userà un valore calcolato ogni notte. Su quale valore addestri il modello?**

- **A.** Su quello aggiornato al secondo, più preciso
- **B.** Su quello della notte prima, come lo vedrà l'app
- **C.** Su tutti e due insieme

<details>
<summary>Risposta</summary>

**B.** Il modello deve imparare quanto fidarsi di un dato vecchio di qualche ora. Se lo addestri su dati freschi si fiderà troppo.

</details>

**4. L'AUC in produzione è uguale a quella del notebook. Puoi escludere lo skew?**

- **A.** Sì, l'AUC misura tutto
- **B.** Sì, se i clienti sono tanti
- **C.** No: se tutti i valori si spostano insieme l'ordine non cambia, ma la soglia non funziona più

<details>
<summary>Risposta</summary>

**C.** Nella lezione l'AUC resta 0,976 e le frodi bloccate passano dall'82% allo zero.

</details>

**5. Qual è il modo più sicuro per evitare differenze?**

- **A.** Scrivere la formula due volte, con molta attenzione
- **B.** Avere una sola funzione usata da training e app, e confrontare ogni giorno un campione
- **C.** Riaddestrare più spesso

<details>
<summary>Risposta</summary>

**B.** Due copie prima o poi divergono. Il confronto quotidiano prende anche quello che la funzione comune non può evitare.

</details>

## Per approfondire

- [Google: Rules of Machine Learning (rules 29-37)](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [Feast: Quickstart](https://docs.feast.dev/getting-started/quickstart)
- [pandas: merge_asof](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html)

---

[← 41. Model serving: mettere un modello a disposizione di un'app](../41-model-serving/README.it.md) &nbsp;·&nbsp; [43. Docker e CI/CD: pubblicare senza rompere niente →](../43-docker-cicd/README.it.md)
