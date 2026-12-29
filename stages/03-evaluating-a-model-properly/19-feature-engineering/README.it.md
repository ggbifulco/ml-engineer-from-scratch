[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Feature engineering: dare al modello le domande giuste

"200 euro" dice poco, "dieci volte la spesa abituale" dice quasi tutto. Impari a costruire feature che aiutano davvero: rapporti, date, categorie, medie nel tempo e valori mancanti.

[English](README.md) · Italiano &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/19-feature-engineering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/feature-engineering)

## A cosa serve

Un pagamento da 200 euro è sospetto? Non puoi rispondere, e nemmeno il modello. Per chi di solito spende 180 euro è normale. Per chi di solito ne spende 20 è un campanello d'allarme.

La colonna "importo" da sola dice poco. La colonna "importo diviso per la spesa abituale" dice quasi tutto. Nei dati di partenza c'erano già tutte e due le informazioni, ma nessuno aveva fatto la domanda giusta.

Questo lavoro si chiama **feature engineering**: trasformare i dati grezzi in colonne (le **feature**) che rendano la risposta facile da trovare. Sulle tabelle spesso conta più della scelta del modello, ed è il punto in cui entra in gioco quello che sai tu, o chi fa quel lavoro da vent'anni.

In questa lezione costruirai le trasformazioni che servono più spesso:

- rapporti, differenze e logaritmi;
- date e orari, che girano in cerchio;
- categorie, poche o migliaia;
- medie nel tempo, senza guardare il futuro;
- valori mancanti, che a volte parlano più di quelli presenti.

## Come funziona

### Perché il modello non ci arriva da solo

Un modello lineare sa solo pesare e sommare le colonne. Non sa dividere una colonna per un'altra. Un modello ad alberi sa fare domande come "importo > 100?", ma per imitare una divisione gliene servono decine. Se il rapporto glielo dai già pronto, basta una domanda sola.

![Importo e spesa abituale di 700 pagamenti](figures/ratio.it.svg)

*Guardando solo l'altezza (l'importo) blu e arancione si mescolano. Guardando la distanza dalla linea si separano.*

Le trasformazioni numeriche che rendono di più:

| Trasformazione | Esempio | Quando serve |
|---|---|---|
| Rapporto | importo / spesa abituale | Conta il confronto, non il valore |
| Differenza | prezzo − prezzo del mese scorso | Conta il cambiamento |
| Per unità | euro al metro quadro | Oggetti di dimensioni diverse |
| Logaritmo | $\ln(\text{importo})$ | Pochi valori enormi, tanti piccoli |

Il logaritmo merita una parola in più. Tra 10 e 20 euro c'è lo stesso *rapporto* che tra 1.000 e 2.000: il doppio. Con il logaritmo le due distanze diventano uguali, 0,69. Per soldi, abitanti e visite di un sito è quasi sempre la scala naturale.

### Il tempo gira in cerchio

Le 23 e mezzanotte distano un'ora. Ma se scrivi l'ora come numero, 23 e 0 sembrano agli estremi opposti. La soluzione è mettere le ore su un orologio e usare le due coordinate di ogni punto:

$$
x = \sin\!\left(\frac{2\pi \cdot \text{ora}}{24}\right)
\qquad
y = \cos\!\left(\frac{2\pi \cdot \text{ora}}{24}\right)
$$

$2\pi$ è un giro completo in radianti, quindi $\text{ora}/24$ è la frazione di giro. Seno e coseno sono solo la posizione orizzontale e verticale del punto.

![Le ore messe su un cerchio](figures/clock.it.svg)

*Servono due colonne: con il solo seno, le 3 del mattino e le 9 avrebbero lo stesso valore.*

Vale lo stesso per i giorni della settimana (dividi per 7) e i mesi (per 12). Dalle date puoi ricavare molto altro: giorno festivo, giorni alla fine del mese, giorni dall'ultimo acquisto. Con i modelli ad alberi il cerchio serve meno, perché possono tagliare la giornata in più pezzi.

### Le categorie

"Roma", "Milano", "Torino" non sono numeri. Scrivere 1, 2, 3 sarebbe un errore per un modello lineare: penserebbe che Torino valga tre volte Roma. Con poche categorie si usa il **one-hot encoding**: una colonna per città, con 1 in quella giusta e 0 nelle altre.

E con 2.000 negozi? Duemila colonne quasi vuote. Un'alternativa è il **target encoding**: sostituisci ogni negozio con la media della risposta in quel negozio, per esempio la sua percentuale di frodi. Una colonna sola, molto informativa. E molto pericolosa.

### La trappola del target encoding

Pensa a un negozio con **una** vendita, che era una frode. La sua media è 100%. Quando il modello guarda quella riga legge "100%", che è esattamente la risposta. È leakage: hai scritto la soluzione nel testo dell'esercizio.

La difesa si chiama **out-of-fold**. Dividi il training in cinque parti e calcola il codice di ogni parte usando solo le altre quattro.

![Come si calcola il codice out-of-fold](figures/fold.it.svg)

*Nessuna riga contribuisce al proprio codice.*

La seconda difesa riguarda i negozi con pochi dati. Una frode su una vendita non vuol dire 100% di frodi. Si mescola la media del negozio con quella generale, come se ogni negozio avesse già $m$ vendite "normali" alle spalle:

$$
\text{codice} = \frac{\text{somma del negozio} + m \cdot \text{media generale}}{\text{numero di vendite} + m}
$$

$m$ è la forza del freno. Con una media generale del 10% e $m = 20$, un negozio con 1 frode su 1 vendita riceve $(1 + 2)/21 \approx 0{,}14$. Uno con 200 su 200 riceve 0,92.

![Il codice al crescere delle vendite](figures/shrink.it.svg)

*Tutti i negozi del grafico hanno solo frodi. Più vendite ci sono, più il codice si stacca dalla media generale.*

### Medie nel tempo: fermarsi un attimo prima

"Quanto spende di solito questo cliente?" è una media degli ultimi 30 giorni. Ma ultimi rispetto a quando? Rispetto al **momento della decisione**, e senza contare il pagamento da decidere.

![La finestra di 30 giorni prima del pagamento](figures/window.it.svg)

*Con il pagamento da 200 euro dentro la media sarebbe 80, e 200 non sembrerebbe più così strano.*

Una feature costruita così si dice **point-in-time**: usa solo ciò che si sapeva in quel momento. È facile da capire e difficile da rispettare, perché le tabelle di solito contengono la situazione di *oggi*.

### I valori mancanti

Un campo vuoto ha sempre un motivo. Il sensore era rotto, il cliente non ha voluto rispondere, l'esame non è stato prescritto perché il paziente stava bene. Spesso quel motivo aiuta a prevedere.

Quindi due mosse: riempi il buco con un valore neutro, come la **mediana** (il valore che sta a metà quando li metti in ordine), e aggiungi una colonna che vale 1 se il dato mancava. Molti modelli ad alberi accettano direttamente i buchi, e decidono da soli da che parte mandarli.

## Scriviamo il codice

### Passo 1: la domanda giusta

Seimila pagamenti finti. Ogni cliente ha una sua spesa abituale e chi ruba la carta spende circa quattro volte tanto. `quality` addestra una regressione logistica sulla prima metà e misura la ROC AUC sulla seconda: 0,5 è tirare a caso, 1 è perfetto.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

n = 6000
usual = rng.lognormal(3.5, 0.9, n)                         # what each customer normally spends
fraud = (rng.random(n) < 0.1).astype(int)
amount = usual * rng.lognormal(0, 0.4, n) * np.where(fraud, 4, 1)   # a thief spends 4 times as much
half = n // 2

def quality(*columns):                                     # learn on one half, test on the other
    X = np.column_stack(columns)
    X = (X - X[:half].mean(0)) / X[:half].std(0)
    model = LogisticRegression().fit(X[:half], fraud[:half])
    return roc_auc_score(fraud[half:], model.predict_proba(X[half:])[:, 1])

print(f"amount                    {quality(amount):.3f}")
print(f"amount and usual spend    {quality(amount, usual):.3f}")
print(f"amount / usual spend      {quality(amount / usual):.3f}")
print(f"logarithm of the ratio    {quality(np.log(amount / usual)):.3f}")
```
```text
amount                    0.844
amount and usual spend    0.983
amount / usual spend      0.994
logarithm of the ratio    0.994
```

Con il solo importo 0,844. Dando al modello anche la spesa abituale 0,983. Con una sola colonna, il rapporto, 0,994. Meno colonne, risultato migliore.

Il logaritmo del rapporto dà la stessa AUC: non cambia l'ordine dei casi, e la ROC AUC guarda solo l'ordine. Cambia però le probabilità, che diventano più realistiche.

### Passo 2: orari e date

```python
hours = np.array([23, 0, 12])
angle = 2 * np.pi * hours / 24
circle = np.column_stack([np.sin(angle), np.cos(angle)])
print("as numbers:   23 to 0 =", abs(hours[0] - hours[1]), "  23 to 12 =", abs(hours[0] - hours[2]))
far = lambda i, j: np.linalg.norm(circle[i] - circle[j]).round(2)
print("on the clock: 23 to 0 =", far(0, 1), "  23 to 12 =", far(0, 2))

day = pd.Series(pd.to_datetime(["2026-12-24", "2026-12-28"]))
print(pd.DataFrame({"weekday": day.dt.day_name(), "month": day.dt.month,
                    "days to Christmas": (pd.Timestamp("2026-12-25") - day).dt.days}))
```
```text
as numbers:   23 to 0 = 23   23 to 12 = 11
on the clock: 23 to 0 = 0.26   23 to 12 = 1.98
    weekday  month  days to Christmas
0  Thursday     12                  1
1    Monday     12                 -3
```

Come numeri, le 23 sono più lontane da mezzanotte che da mezzogiorno. Sull'orologio è il contrario, come nella realtà.

L'accessorio `.dt` di pandas estrae pezzi da una colonna di date. "Giorni a Natale" è un buon esempio di feature nata dalla conoscenza del lavoro: per un negozio di giocattoli vale più del mese.

### Passo 3: poche categorie

```python
print(pd.get_dummies(pd.Series(["Rome", "Milan", "Rome", "Turin"]), dtype=int))
```
```text
   Milan  Rome  Turin
0      0     1      0
1      1     0      0
2      0     1      0
3      0     0      1
```

Una colonna per città, un solo 1 in ogni riga. Se in produzione arriva "Bari", che il modello non ha mai visto, tutte le colonne valgono 0: è un comportamento ragionevole, ma devi averlo deciso tu.

### Passo 4: il target encoding sbagliato

Duemila negozi e una risposta che è un lancio di moneta: il negozio non c'entra **niente**. Calcoliamo la media della risposta per ogni negozio e la rimettiamo nelle righe. `link` è la correlazione: 0 vuol dire nessun legame, 1 legame perfetto.

```python
shops = pd.DataFrame({"shop": rng.integers(0, 2000, n),    # 2,000 shops that have nothing to do
                      "y": rng.integers(0, 2, n)})         # with the answer: it is a coin flip
train, test = shops[:4000], shops[4000:]

def averages(keys, y, smooth=0):                           # average answer of each shop
    g = y.groupby(keys).agg(["sum", "count"])
    return (g["sum"] + smooth * y.mean()) / (g["count"] + smooth)

link = lambda a, b: np.corrcoef(a, b)[0, 1]
table = averages(train["shop"], train["y"])
known = train["shop"].map(table)
new = test["shop"].map(table).fillna(train["y"].mean())    # shops never seen: the general average
print(f"link with the answer: on training data {link(known, train['y']):.2f}, "
      f"on new data {link(new, test['y']):.2f}")
```
```text
link with the answer: on training data 0.65, on new data 0.02
```

Sul training il legame è 0,65, fortissimo. Sui dati nuovi 0,02, cioè nulla. Con circa due vendite a negozio, metà di ogni media è la risposta della riga stessa. Un modello si affiderebbe a questa colonna più che a tutte le altre, e fallirebbe.

![Il legame tra codice e risposta nei tre casi](figures/target.it.svg)

*La risposta era casuale: l'unico valore onesto è zero.*

### Passo 5: il target encoding giusto

`fold` assegna a ogni riga una parte da 0 a 4. Per ogni parte, `rest` contiene tutte le altre righe: le medie si calcolano lì.

```python
def out_of_fold(d, smooth=20, folds=5):
    result, fold = pd.Series(0.0, index=d.index), rng.integers(0, folds, len(d))
    for f in range(folds):
        rest = d[fold != f]                                # everyone else computes your average
        code = d["shop"][fold == f].map(averages(rest["shop"], rest["y"], smooth))
        result[fold == f] = code.fillna(rest["y"].mean())
    return result

print(f"done properly: training {link(out_of_fold(train), train['y']):.2f}")
for count in (1, 10, 200):
    print(f"shop with {count:3d} sales, all frauds: code {(count + 20 * 0.1) / (count + 20):.2f}")
```
```text
done properly: training -0.00
shop with   1 sales, all frauds: code 0.14
shop with  10 sales, all frauds: code 0.40
shop with 200 sales, all frauds: code 0.92
```

Il legame finto è sparito. Adesso, se un negozio fosse davvero più rischioso, il codice lo direbbe senza gonfiarlo.

Le altre righe mostrano il freno: una sola frode porta il codice dal 10% al 14%, dieci al 40%, duecento al 92%. Ci si fida in proporzione alle prove.

### Passo 6: la spesa abituale senza guardare il presente

`rolling("30D")` calcola la media su una finestra mobile di 30 giorni. L'opzione `closed="left"` chiude la finestra un attimo **prima** della riga corrente.

```python
tx = pd.DataFrame({"user": ["Ada", "Ada", "Ada", "Leo", "Leo"],
                   "day": pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-20",
                                          "2026-01-02", "2026-01-03"]),
                   "amount": [10, 30, 200, 5, 7]})
by_user = tx.set_index("day").groupby("user")["amount"]
tx["with today"] = by_user.rolling("30D").mean().to_numpy()
tx["only before"] = by_user.rolling("30D", closed="left").mean().to_numpy()
tx["ratio"] = (tx["amount"] / tx["only before"]).round(1)
print(tx)
```
```text
  user        day  amount  with today  only before  ratio
0  Ada 2026-01-01      10        10.0          NaN    NaN
1  Ada 2026-01-05      30        20.0         10.0    3.0
2  Ada 2026-01-20     200        80.0         20.0   10.0
3  Leo 2026-01-02       5         5.0          NaN    NaN
4  Leo 2026-01-03       7         6.0          5.0    1.4
```

Guarda il pagamento di Ada da 200 euro. Contando anche oggi, la media è 80 e il rapporto sarebbe 2,5: quasi normale. Contando solo il passato, la media è 20 e il rapporto **10**.

Le prime righe di ogni cliente sono `NaN`, "non è un numero": non c'è ancora un passato. È giusto così. Un cliente nuovo *è* un'informazione, non un errore da nascondere.

### Passo 7: il silenzio che parla

Il reddito non ha nessun legame con le frodi, ma chi ruba un'identità spesso lascia il campo vuoto: 60% delle volte contro 10%.

```python
income = rng.normal(30, 8, n)                              # thousands of euros
hidden = rng.random(n) < np.where(fraud, 0.6, 0.1)         # thieves often leave it blank
seen = np.where(hidden, np.nan, income)
filled = np.where(hidden, np.nanmedian(seen[:half]), seen) # the median, from the training half
print(f"filled with the median       {quality(filled):.3f}")
print(f"plus a column 'was missing'  {quality(filled, hidden):.3f}")
```
```text
filled with the median       0.500
plus a column 'was missing'  0.749
```

Riempiendo con la mediana si butta via tutto: 0,500, una moneta. Aggiungendo la colonna "mancava" si arriva a 0,749. L'informazione non era nel reddito, era nella sua **assenza**.

Nota `seen[:half]`: la mediana è calcolata solo sulla metà di training. Anche una mediana si impara dai dati.

Per eseguirlo: `python learn.py run 19`.

## In produzione

### Con scikit-learn

Un `ColumnTransformer` applica a ogni gruppo di colonne la sua trasformazione. Dentro una pipeline, tutto viene imparato solo dal training. `TargetEncoder` fa già da solo l'out-of-fold e il freno.

```python
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

prepare = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
     ["income", "ratio"]),
    (OneHotEncoder(handle_unknown="ignore"), ["city"]),        # a few values
    (TargetEncoder(smooth="auto"), ["shop"]),                  # thousands of values
)
model = make_pipeline(prepare, LogisticRegression())
model.fit(train[["income", "ratio", "city", "shop"]], train["fraud"])
```

`add_indicator=True` aggiunge la colonna "mancava", `handle_unknown="ignore"` gestisce le città mai viste.

### Un metodo per non perdersi

Con cinquanta idee e nessun ordine si finisce per aggiungere tutto. Meglio così:

1. **parla con chi fa quel lavoro** e chiedi "che cosa guardi per primo?". Le risposte sono feature;
2. scrivi per ognuna un'ipotesi in una riga: "chi ha cambiato telefono da poco è più a rischio";
3. aggiungine **una alla volta** e misura con la cross-validation;
4. tienila solo se il miglioramento supera l'oscillazione normale del punteggio;
5. ogni tanto fai il contrario: togline una e guarda se cambia qualcosa.

Per capire quanto conta una feature nel modello finito usa la **permutation importance**: mescoli a caso i valori di quella colonna nella validation e misuri quanto peggiora il punteggio. Se non peggiora, non serviva.

### Ogni feature ha un costo

Una colonna in più è codice da mantenere, un sistema da interrogare, un'altra cosa che può rompersi alle tre di notte. Tieni un catalogo: nome, definizione, da dove arriva, quando è disponibile, chi ne risponde. Se due squadre calcolano "clienti attivi" in due modi diversi, prima o poi litigheranno sui risultati.

### Identica in due posti

La stessa feature va calcolata due volte: nel notebook su milioni di righe, e in produzione su una riga sola in pochi millisecondi. Se i due codici sono diversi, i risultati saranno diversi. È uno dei guasti più comuni, e gli dedichiamo una lezione intera nel modulo sulla produzione.

### E il deep learning?

Con immagini, suoni e testo le feature le impara la rete: è uno dei motivi del suo successo. Sulle tabelle no, o molto meno. Rapporti, medie nel tempo e unione di tabelle diverse restano compito tuo.

## Errori tipici

**Il rapporto divide per zero.** Un cliente nuovo ha spesa abituale 0, e il rapporto diventa infinito. Decidi prima: valore mancante, oppure un piccolo numero aggiunto al denominatore.

**La finestra include il presente.** Il controllo è semplice: la feature di un pagamento non deve cambiare se modifichi l'importo di *quel* pagamento.

**Usi il valore di oggi per giudicare il passato.** La tabella dice che il cliente è "premium", ma lo è diventato dopo. Serve la situazione com'era quel giorno, quindi lo storico delle modifiche.

**Una categoria nuova manda in errore il servizio.** Un negozio aperto ieri non ha un codice. Prevedi un valore di riserva, di solito la media generale, e provalo in un test.

**Ti fidi dell'importanza calcolata dagli alberi.** Quella predefinita favorisce le colonne con tanti valori diversi, perfino un identificativo casuale. Meglio la permutation importance sulla validation.

**Aggiungi l'identificativo del cliente.** Il modello impara a memoria le persone. Va bene per raggruppare, non come feature.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Feature | Una colonna che il modello usa per rispondere |
| Feature engineering | Costruire colonne che rendano la risposta facile da trovare |
| One-hot encoding | Una colonna per categoria, con un solo 1 per riga |
| Target encoding | Sostituire la categoria con la media della risposta |
| Out-of-fold | Calcolare il codice di una riga usando solo le altre parti dei dati |
| Smoothing | Avvicinare alla media generale le categorie con pochi esempi |
| Point-in-time | Che usa solo ciò che si sapeva in quel momento |
| Finestra mobile | Un periodo, come 30 giorni, che si sposta con la riga |
| Mediana | Il valore a metà quando metti i numeri in ordine |
| Permutation importance | Quanto peggiora il modello se mescoli una colonna |
| NaN | Il modo in cui pandas segna un valore mancante |

## Esercizio: Feature che non guardano il futuro

- **`point_in_time`** unisce a ogni evento il valore di una feature **come era in quel momento**. La tabella delle feature contiene più versioni per lo stesso cliente, ognuna con la data in cui è diventata nota: ti serve l'ultima già nota all'ora dell'evento. Se è più vecchia di `max_age`, meglio lasciare vuoto. *Suggerimento: `pd.merge_asof` fa quasi tutto, ma vuole le tabelle ordinate per data. Alla fine rimetti le righe nell'ordine di partenza.*
- **`trailing_sum`** somma i valori dello stesso cliente nel periodo appena prima di ogni evento, senza contare l'evento stesso né quelli avvenuti nello stesso istante. *Suggerimento: le due condizioni sono `tempo < t` e `tempo >= t - window`.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 19
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un negozio ha 3 frodi su 10 vendite, la media generale è 5% e $m = 20$. Qual è il suo codice? *Suggerimento: al numeratore ci sono 3 + 1.*
2. **Il giorno della settimana.** Costruisci seno e coseno per i sette giorni e controlla che domenica disti da lunedì quanto lunedì da martedì. *Suggerimento: dividi per 7, non per 24.*
3. **Un negozio davvero rischioso.** Nel passo 4 cambia i dati in modo che i negozi con numero sotto 200 abbiano il 90% di risposte uguali a 1. Il codice out-of-fold lo scopre sui dati nuovi? *Suggerimento: `np.where(shops["shop"] < 200, 0.9, 0.5)`.*
4. **Il tempo passato.** Nel passo 6 aggiungi "giorni dall'ultimo pagamento dello stesso cliente". *Suggerimento: `groupby("user")["day"].diff()`.*

**Hai finito quando** su un dataset di transazioni hai scritto dieci ipotesi, hai costruito le dieci feature, sai dire quali hanno retto alla prova e il modello finale ne usa al massimo cinque.

## Mettiti alla prova

**1. Perché "importo diviso per spesa abituale" funziona meglio di "importo"?**

- **A.** Perché è un numero più piccolo
- **B.** Perché i modelli non accettano importi in euro
- **C.** Perché mette in una colonna sola il confronto che conta: 200 euro sono normali per qualcuno e strani per un altro

<details>
<summary>Risposta</summary>

**C.** La feature porta dentro il modello una conoscenza che avevi tu. Nella lezione l'AUC passa da 0,844 a 0,994.

</details>

**2. Come rappresenti l'ora del giorno in un modello lineare?**

- **A.** Con un numero da 0 a 23
- **B.** Con due colonne, seno e coseno, che la mettono su un cerchio
- **C.** Con la parola "mattina"

<details>
<summary>Risposta</summary>

**B.** Con un numero solo, le 23 e mezzanotte sembrano lontanissime. Sul cerchio sono vicine.

</details>

**3. Sostituisci ogni negozio con la sua percentuale di frodi, calcolata su tutto il training. Perché è un problema?**

- **A.** Perché la percentuale di ogni riga contiene già la risposta di quella riga
- **B.** Perché le percentuali sono troppo piccole
- **C.** Perché i negozi sono troppo pochi

<details>
<summary>Risposta</summary>

**A.** Con due vendite per negozio, metà della media è la risposta stessa. Il modello si fida e poi fallisce. Si calcola out-of-fold.

</details>

**4. Calcoli la "media degli ultimi 30 giorni" di un cliente per giudicare un pagamento. Che cosa devi escludere?**

- **A.** I pagamenti piccoli
- **B.** I fine settimana
- **C.** Il pagamento che stai giudicando

<details>
<summary>Risposta</summary>

**C.** Se è dentro la media, un pagamento enorme si nasconde da solo: alza il valore con cui lo confronti.

</details>

**5. Il reddito manca nel 15% delle righe. Che cosa fai come primo tentativo?**

- **A.** Elimini quelle righe
- **B.** Riempi con la mediana del training e aggiungi una colonna che dice "mancava"
- **C.** Metti zero

<details>
<summary>Risposta</summary>

**B.** Che il dato manchi può essere l'informazione più utile. Zero, invece, verrebbe letto come un reddito nullo.

</details>

## Per approfondire

- [scikit-learn: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Kaggle Learn: Feature Engineering](https://www.kaggle.com/learn/feature-engineering)
- [pandas: Time series and date functionality](https://pandas.pydata.org/docs/user_guide/timeseries.html)

---

[← 18. Classi rare e probabilità calibrate](../18-calibration-imbalance/README.it.md) &nbsp;·&nbsp; [20. Serie temporali: prevedere i prossimi giorni →](../20-time-series/README.it.md)
