[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Classi rare e probabilità calibrate

Se il modello dice 30%, succede davvero 30 volte su 100? Impari a controllarlo, a capire perché bilanciare le classi rovina le probabilità e a correggerle in tre modi.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/18-calibration-imbalance/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/calibration-imbalance)

## A cosa serve

Una banca presta 10.000 euro a mille persone. Il modello dice che ciascuna ha il 6% di probabilità di non restituirli. Quanti soldi deve mettere da parte la banca? Semplice: $10.000 \times 0{,}06 = 600$ euro a persona, 600.000 in tutto.

Ma se il modello, per come è stato addestrato, dicesse 32% invece di 6%? La banca bloccherebbe 3,2 milioni e rifiuterebbe clienti ottimi. Il bello è che la sua **ROC AUC** potrebbe essere identica: mette i clienti nell'ordine giusto, sbaglia solo i numeri.

L'ordine basta per decidere *chi chiamare per primo*. Appena moltiplichi una probabilità per dei soldi, o la confronti con una soglia calcolata, il numero deve essere **vero**. Un modello così si dice **calibrato**.

La calibrazione si rompe soprattutto quando la classe che ti interessa è rara, perché tutti i consigli che si trovano in giro dicono di "bilanciare i dati". In questa lezione imparerai:

- a controllare se le probabilità sono oneste;
- a capire che cosa succede davvero quando bilanci le classi;
- a correggere le probabilità con una formula, con **Platt scaling** e con **isotonic regression**;
- a decidere che cosa fare quando gli esempi rari sono pochissimi.

## Come funziona

### Che cosa vuol dire "calibrato"

Pensa alle previsioni del tempo. Prendi tutti i giorni in cui il meteo ha detto "pioggia al 70%". Se ha piovuto in circa 70 di quei giorni su 100, il meteo è calibrato. In simboli:

$$
P(\text{succede} \mid \text{il modello dice } p) = p
$$

La barra verticale si legge "sapendo che": *la probabilità che succeda, sapendo che il modello ha detto $p$, è proprio $p$*.

Nota che cosa **non** dice. Un meteo che ogni giorno risponde "30%", in una città dove piove 30 giorni su 100, è calibrato alla perfezione, ed è del tutto inutile. Quindi servono due qualità diverse:

- **distinguere**: dare numeri alti ai casi veri e bassi agli altri. La misura la ROC AUC;
- **essere calibrato**: usare numeri che corrispondono alla realtà.

### Come si controlla

Su un singolo caso non puoi verificare niente: ha detto 70% e non è successo, può capitare. Devi mettere insieme casi simili. Si fa così:

1. ordina le previsioni dalla più bassa alla più alta e dividile in fasce, per esempio dieci, con lo stesso numero di casi;
2. in ogni fascia calcola la probabilità media prevista e la percentuale di casi in cui è successo davvero;
3. confronta i due numeri.

Il grafico che ne esce si chiama **reliability diagram**, "diagramma di affidabilità".

![Il reliability diagram dei due modelli](figures/diagram.it.svg)

*Il modello verde segue la diagonale. Quello arancione dice 86% dove succede il 34% delle volte.*

Per riassumerlo in un numero si usa l'**ECE** (*expected calibration error*), cioè lo scarto medio tra quello che il modello dice e quello che succede:

$$
\text{ECE} = \sum_{g} \frac{n_g}{n}\,\bigl|\,\text{prevista}_g - \text{osservata}_g\,\bigr|
$$

$n_g$ è il numero di casi nella fascia $g$, $n$ il totale. Un ECE di 0,02 vuol dire: in media sbaglia di 2 punti percentuali.

C'è poi il **Brier score**, che è semplicemente l'errore quadratico tra probabilità e risultato (1 se è successo, 0 se no):

$$
\text{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)^2
$$

Misura insieme le due qualità: scende se distingui meglio *e* se sei più calibrato.

### Che cosa succede quando bilanci le classi

I prestiti non restituiti sono 6 su 100. Un consiglio che troverai ovunque è: "il modello ignorerà la classe rara, quindi copiala finché diventa metà dei dati". Questa tecnica si chiama **oversampling**.

![Il mondo reale e quello mostrato al modello](figures/balance.it.svg)

*Il modello impara dal secondo quadro, e pensa che un prestito su due finisca male.*

Le copie non aggiungono informazioni: sono righe che avevi già. Cambia solo la percentuale di partenza, e il modello ci crede. Il risultato: l'ordine dei clienti resta quasi uguale, ma tutte le probabilità si gonfiano.

Lo stesso accade se dai più peso alla classe rara, per esempio con `class_weight="balanced"`, o se butti via una parte dei casi frequenti (**undersampling**).

Ma allora perché si fa? Di solito per un equivoco. Con la soglia fissa a 0,5 il modello addestrato sui dati veri non segnala quasi mai nessuno, e sembra "ignorare" la classe rara. Non la ignora: le assegna probabilità oneste, quindi basse. La cura giusta è **spostare la soglia**, come hai fatto nella lezione sulla regressione logistica.

### Prima correzione: una formula

Se sai quanto hai alterato le percentuali, puoi tornare indietro. Ricordi gli odds, cioè $p/(1-p)$? Bilanciare moltiplica gli odds sempre per lo stesso numero. Quindi basta dividere:

$$
\text{odds veri} = \text{odds del modello} \times
\frac{r / (1 - r)}{t / (1 - t)}
$$

$r$ è la percentuale vera di casi rari, $t$ quella usata nel training. Con $t = 0{,}5$ il denominatore vale 1, e con $r = 0{,}062$ si moltiplica per 0,066. Un cliente a cui il modello dava 50% (odds 1) diventa 6,2%.

Questa formula torna utile anche quando la realtà cambia: se i casi rari passano dal 6% al 3%, puoi aggiornare le probabilità senza riaddestrare.

### Seconda correzione: Platt scaling

Spesso non sai perché le probabilità sono sbagliate. Allora impari la correzione dai dati. Metti da parte qualche migliaio di casi, guarda i punteggi $z$ del modello e addestra una piccola regressione logistica con **una sola feature**, il punteggio stesso:

$$
p = \sigma(a \cdot z + b)
$$

Solo due numeri da trovare: $a$ corregge un modello troppo sicuro o troppo timido, $b$ sposta tutto in su o in giù. Si chiama **Platt scaling**. Una versione ancora più semplice, il **temperature scaling**, usa solo $a$, ed è la più comune con le reti neurali.

### Terza correzione: isotonic regression

E se la correzione giusta non ha la forma di una S? La **isotonic regression** chiede una sola cosa: *se il punteggio sale, la probabilità non deve scendere*. Il risultato è una scala a gradini.

![Platt e isotonic a confronto](figures/maps.it.svg)

*Con 5.000 casi i gradini blu seguono bene la curva verde. Con 100 casi la scala arancione è quasi inventata.*

È più flessibile, quindi ha bisogno di più dati. Regola pratica: sotto il migliaio di casi usa Platt, sopra prova entrambe e confronta.

## Scriviamo il codice

### Passo 1: il meteo di venti giorni

Dieci volte ha detto 10%, dieci volte 70%. Contiamo che cosa è successo.

```python
import numpy as np

said = np.array([0.1] * 10 + [0.7] * 10)                   # what the forecaster said
rained = np.array([1] + [0] * 9 + [1] * 5 + [0] * 5)       # what happened
for p in (0.1, 0.7):
    days = said == p
    print(f"said {p:.0%}: it rained {rained[days].mean():.0%} of the times, over {days.sum()} days")
```
```text
said 10%: it rained 10% of the times, over 10 days
said 70%: it rained 50% of the times, over 10 days
```

Sul 10% è perfetto, sul 70% sembra esagerare: ha piovuto metà delle volte. Ma sono solo dieci giorni, e la differenza è di due giorni di pioggia. Tienilo a mente: ci torneremo nell'ultimo passo.

### Passo 2: prestiti e probabilità oneste

Creiamo 45.000 prestiti finti, di cui circa 6 su 100 non restituiti, e li dividiamo in tre gruppi: training, calibrazione, test. `reliability` divide le previsioni in fasce con lo stesso numero di prestiti: `np.quantile` trova i confini e `np.digitize` dice in quale fascia cade ogni valore.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)

def loans(n):
    X = rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(X @ [1.5, -1, 0.5, 0] - 4)))
    return X, (rng.random(n) < p).astype(int)              # 1: the loan is not paid back

def reliability(y, p, bins=5):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])
    group = np.digitize(p, edges)                          # groups with the same number of loans
    parts = [group == g for g in range(bins) if (group == g).any()]
    return [(p[part].mean(), y[part].mean(), part.mean()) for part in parts]

def ece(y, p): return sum(share * abs(a - b) for a, b, share in reliability(y, p, 10))

Xtr, ytr = loans(20_000)
Xcal, ycal = loans(5_000)                                  # kept aside for the corrections
Xte, yte = loans(20_000)
print(f"loans not paid back: {ytr.mean():.1%}")
plain = LogisticRegression().fit(Xtr, ytr)
p_plain = plain.predict_proba(Xte)[:, 1]
for a, b, _ in reliability(yte, p_plain):
    print(f"predicted {a:6.1%}   observed {b:6.1%}")
print(f"ECE {ece(yte, p_plain):.4f}")
```
```text
loans not paid back: 6.2%
predicted   0.2%   observed   0.3%
predicted   0.8%   observed   0.7%
predicted   2.1%   observed   1.5%
predicted   5.4%   observed   5.0%
predicted  22.7%   observed  23.1%
ECE 0.0034
```

Le due colonne coincidono quasi ovunque, e l'ECE è 0,0034: in media sbaglia di un terzo di punto. La regressione logistica addestrata sui dati veri è già calibrata, senza fare niente.

Guarda la penultima riga: anche tra il quinto di clienti **più rischiosi** la probabilità media è solo 23%. Per questo con la soglia a 0,5 non segnalerebbe quasi nessuno.

### Passo 3: bilanciare

`rng.choice(bad, len(good))` ripesca i prestiti non restituiti, con ripetizione, finché sono tanti quanti gli altri.

```python
bad, good = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
rows = np.concatenate([good, rng.choice(bad, len(good))])  # copy the bad ones until they are half
over = LogisticRegression().fit(Xtr[rows], ytr[rows])
p_over = over.predict_proba(Xte)[:, 1]

def report(name, p):
    print(f"{name:18s} average {p.mean():5.1%}  AUC {roc_auc_score(yte, p):.3f}  "
          f"ECE {ece(yte, p):.3f}  Brier {((p - yte) ** 2).mean():.3f}")

print(f"truth: {yte.mean():.1%}")
report("as they are", p_plain)
report("half and half", p_over)
```
```text
truth: 6.1%
as they are        average  6.2%  AUC 0.880  ECE 0.003  Brier 0.045
half and half      average 31.6%  AUC 0.880  ECE 0.255  Brier 0.147
```

L'AUC è identica: 0,880 contro 0,880. Copiare le righe non ha insegnato **niente** di nuovo. In cambio la probabilità media è passata dal 6% al 32%, e il Brier score è triplicato.

### Passo 4: tornare indietro con la formula

```python
def back_to_reality(p, train_share, real_share):
    odds = p / (1 - p)
    odds *= (real_share / (1 - real_share)) / (train_share / (1 - train_share))
    return odds / (1 + odds)

report("corrected prior", back_to_reality(p_over, 0.5, ytr.mean()))
```
```text
corrected prior    average  6.2%  AUC 0.880  ECE 0.003  Brier 0.045
```

Stessi numeri del modello onesto. La formula funziona perché sapevamo esattamente che cosa avevamo alterato.

### Passo 5: Platt scaling

Fingiamo ora di non sapere perché le probabilità sono gonfiate. `decision_function` restituisce il punteggio prima della sigmoide. Addestriamo la mini regressione sui 5.000 prestiti messi da parte. `C=1e6` toglie quasi del tutto la penalità sui pesi: con due soli parametri non serve.

```python
z = over.decision_function(Xcal)[:, None]                  # the scores before the sigmoid
platt = LogisticRegression(C=1e6).fit(z, ycal)             # two numbers: a slope and a shift
print(f"slope {platt.coef_[0, 0]:.2f}, shift {platt.intercept_[0]:.2f}")
report("Platt scaling", platt.predict_proba(over.decision_function(Xte)[:, None])[:, 1])
```
```text
slope 1.05, shift -2.75
Platt scaling      average  6.2%  AUC 0.880  ECE 0.002  Brier 0.045
```

La pendenza è 1,05, quasi 1: l'ordine andava già bene. Lo spostamento è −2,75: tutti i punteggi vanno abbassati. Quel numero non è misterioso: è il logaritmo di 0,066, il fattore della formula di prima, a meno di un piccolo errore. I dati l'hanno riscoperto da soli.

### Passo 6: isotonic regression, da zero

L'algoritmo ha un nome buffo, *pool adjacent violators*: "unisci i vicini che violano la regola". Scorri i casi dal punteggio più basso. Ogni nuovo caso è un blocco. Se la media di un blocco è più alta di quella del blocco successivo la regola è violata: li unisci e ricontrolli.

```python
def isotonic(score, y):
    order = score.argsort()
    blocks = []                                            # [sum, how many] of neighbours together
    for v in y[order]:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()                    # it went down: merge the last two blocks
            blocks[-1][0] += total
            blocks[-1][1] += count
    steps = np.concatenate([[t / c] * c for t, c in blocks])
    return lambda new: np.interp(new, score[order], steps)

for n in (100, 1000, 5000):
    f = isotonic(z[:n, 0], ycal[:n])
    report(f"isotonic, {n}", np.clip(f(over.decision_function(Xte)), 0, 1))
```
```text
isotonic, 100      average  3.4%  AUC 0.827  ECE 0.027  Brier 0.050
isotonic, 1000     average  4.8%  AUC 0.877  ECE 0.013  Brier 0.047
isotonic, 5000     average  6.3%  AUC 0.879  ECE 0.005  Brier 0.046
```

Con 100 casi l'ECE è 0,027 e perfino l'**AUC scende**, da 0,880 a 0,827: la scala ha gradini così larghi che clienti diversi ricevono lo stesso numero. Con 5.000 casi è quasi alla pari con Platt. Qui non lo supera, perché la correzione giusta aveva già la forma di una sigmoide.

### Passo 7: quanto costa, e quanto fidarsi della misura

Prima parte: ogni prestito ha un importo. La perdita attesa è la somma di importo per probabilità. Seconda parte: misuriamo l'ECE di un modello **perfetto**, che dice sempre la probabilità esatta, con 100, 1.000 e 10.000 casi.

```python
amounts = rng.lognormal(9, 0.6, len(yte))                  # size of each loan, in euros
lost = (amounts * yte).sum() / 1e6
for name, p in {"as they are": p_plain, "half and half": p_over}.items():
    print(f"{name:14s} expected losses {(amounts * p).sum() / 1e6:6.1f} million, real {lost:.1f}")

for n in (100, 1000, 10_000):                              # a perfect model, measured on n cases
    e = []
    for _ in range(200):
        p = rng.uniform(0, 0.2, n)
        e.append(ece((rng.random(n) < p).astype(int), p))
    print(f"perfect model on {n:5d} cases: ECE {np.mean(e):.3f}")
```
```text
as they are    expected losses   12.0 million, real 11.2
half and half  expected losses   61.2 million, real 11.2
perfect model on   100 cases: ECE 0.068
perfect model on  1000 cases: ECE 0.022
perfect model on 10000 cases: ECE 0.007
```

![Le perdite attese con i due modelli](figures/losses.it.svg)

*I due modelli hanno la stessa AUC. Uno dei due farebbe bloccare alla banca 50 milioni di troppo.*

Le ultime tre righe spiegano i dubbi del passo 1. Con 100 casi anche un modello perfetto ha un ECE di 0,068, solo per effetto del caso.

![L'ECE di un modello perfetto al crescere dei casi](figures/noise.it.svg)

*Prima di dire "è mal calibrato", controlla quanti casi hai usato per misurarlo.*

Per eseguirlo: `python learn.py run 18`.

## In produzione

### Con scikit-learn

`CalibratedClassifierCV` prende un modello qualsiasi e gli aggiunge la correzione, usando la cross-validation per non calibrare sui dati di training.

```python
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.ensemble import HistGradientBoostingClassifier

base = HistGradientBoostingClassifier()
model = CalibratedClassifierCV(base, method="sigmoid", cv=5)   # "isotonic" with many data
model.fit(X_train, y_train)

CalibrationDisplay.from_estimator(model, X_test, y_test, n_bins=10, strategy="quantile")
```

`strategy="quantile"` crea fasce con lo stesso numero di casi. Quella predefinita usa fasce larghe uguali, e con una classe rara lascia quasi vuote quelle alte.

### Quali modelli hanno bisogno di una correzione

| Modello | Com'è di solito |
|---|---|
| Regressione logistica, dati non bilanciati | Già calibrata |
| Gradient boosting fermato in tempo | Abbastanza calibrato, da controllare |
| Random forest | Timida: evita 0% e 100% |
| Reti neurali grandi | Spesso troppo sicure |
| Qualsiasi modello con classi bilanciate a mano | Gonfiato, da correggere sempre |

### Quando la classe rara è davvero rara

Con 40 casi positivi in tutto, nessuna tecnica fa miracoli. In ordine di utilità:

1. **raccogli altri casi veri**, anche solo cento: vale più di qualsiasi trucco;
2. cerca nei casi che il modello trova dubbi, e falli etichettare a una persona;
3. aggiungi feature basate su ciò che sa chi lavora sul campo;
4. se i positivi sono quasi inesistenti, cambia domanda: "quanto è insolito questo caso?". È l'**anomaly detection**, che ha una lezione tutta sua in questo modulo;
5. prova i pesi di classe, e poi ricalibra.

Il **SMOTE**, molto citato, crea esempi rari finti a metà strada tra due esempi veri. Può aiutare, ma con feature come "professione" o "numero di figli" crea persone impossibili. Confrontalo sempre con il semplice spostamento della soglia.

### Calibrare spesso, addestrare meno

Trovare due numeri richiede secondi e poche migliaia di casi recenti. Molte squadre riaddestrano il modello ogni tre mesi e lo ricalibrano ogni settimana. E controllano la calibrazione anche **per gruppo**: un modello può essere giusto in media ed esagerare per una regione mentre è troppo ottimista per un'altra.

## Errori tipici

**Copi i casi rari prima di dividere.** Le copie finiscono sia nel training sia nel test, e l'esame diventa facilissimo. Prima dividi, poi copi solo nel training.

**Bilanci anche il test set.** Il test deve somigliare al mondo vero. Se è metà e metà, la precision che misuri non esisterà mai in produzione.

**Calibri sui dati di training.** Lì il modello è più sicuro di quanto sarà domani, quindi impari la correzione sbagliata.

**Guardi l'ECE da solo.** Un modello che risponde sempre "6%" ha un ECE quasi zero. Accanto metti sempre l'AUC o il Brier score.

**Confronti ECE calcolati con fasce diverse.** Con 10 o con 50 fasce, larghe uguali o piene uguali, escono numeri diversi. Fissa il metodo una volta e non cambiarlo.

**Confondi "probabilità alta" con "motivo valido".** Un 90% ben calibrato dice quanto spesso succede, non perché. Per spiegare una decisione servono altri strumenti.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Calibrato | Quando dice 30%, succede davvero circa 30 volte su 100 |
| Reliability diagram | Grafico che confronta probabilità previste e frequenze osservate |
| ECE | Lo scarto medio tra le due, fascia per fascia |
| Brier score | Errore quadratico tra probabilità e risultato |
| Oversampling | Copiare i casi rari per averne di più |
| Undersampling | Buttare via una parte dei casi frequenti |
| Class weight | Far pesare di più gli errori su una classe |
| Platt scaling | Correggere i punteggi con una pendenza e uno spostamento |
| Temperature scaling | Come Platt, ma con la sola pendenza |
| Isotonic regression | Correggere con una scala a gradini che non scende mai |
| Anomaly detection | Cercare ciò che è insolito, senza esempi etichettati |
| SMOTE | Creare esempi rari finti tra due esempi veri |

## Esercizio: Probabilità di nuovo oneste

- **`fit_temperature`** corregge un modello troppo sicuro (o troppo timido) con **un solo numero**, la temperatura `T`: i punteggi si dividono per `T` prima della sigmoide. Con `T = 1` non cambia nulla, con `T = 2` tutte le probabilità si avvicinano al 50%. Devi trovare la `T` con la cross-entropy più bassa. La loss ha la forma di una valle sola, quindi puoi restringere l'intervallo un po' alla volta. *Suggerimento: a ogni giro prova due punti interni e butta via la parte dietro al peggiore. Lavora sul logaritmo di `T`.*
- **`correct_prior`** è la formula della lezione: hai addestrato con una percentuale di casi positivi, il mondo ne ha un'altra. Deve funzionare anche con probabilità esattamente 0 o 1. *Suggerimento: per non dividere per zero scrivi la formula come `p * f / (p * f + 1 - p)`.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 18
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Hai addestrato con metà casi positivi, ma nella realtà sono il 10%. Il modello dice 80%. Qual è la probabilità corretta? *Suggerimento: gli odds sono 4, e il fattore è $0{,}1/0{,}9$.*
2. **I pesi invece delle copie.** Sostituisci l'oversampling con `LogisticRegression(class_weight="balanced")`. Cambia qualcosa? *Suggerimento: confronta media, AUC ed ECE con la riga "half and half".*
3. **Fasce diverse.** Calcola l'ECE del modello onesto con 5, 20 e 100 fasce. Che cosa noti? *Suggerimento: più fasce vuol dire meno casi in ognuna.*
4. **Il mondo cambia.** Genera un nuovo test in cui i prestiti non restituiti sono circa il doppio (cambia −4 in −3,1) e correggi le probabilità con la formula del passo 4. *Suggerimento: `train_share` è la vecchia percentuale, `real_share` la nuova.*

**Hai finito quando** hai preso un classificatore già addestrato, ne hai disegnato il reliability diagram, hai almeno dimezzato l'ECE senza cambiare l'AUC e hai controllato due sottogruppi.

## Mettiti alla prova

**1. Un modello dice "70%" per cento clienti e 40 di loro non pagano. Com'è il modello?**

- **A.** Ben calibrato
- **B.** Esagera: promette 70 e succede 40
- **C.** Troppo prudente

<details>
<summary>Risposta</summary>

**B.** Calibrato vuol dire che la percentuale detta coincide con quella osservata. Qui c'è uno scarto di 30 punti.

</details>

**2. Copi i casi rari finché sono metà del training. Che cosa succede?**

- **A.** L'AUC resta quasi uguale e le probabilità si gonfiano
- **B.** L'AUC raddoppia
- **C.** Le probabilità diventano più oneste

<details>
<summary>Risposta</summary>

**A.** Il modello vede un mondo dove un prestito su due non viene restituito. Ordina i clienti come prima, ma promette cinque volte il rischio vero.

</details>

**3. Hai solo 200 esempi per calibrare. Quale metodo scegli?**

- **A.** Isotonic regression, perché è più flessibile
- **B.** Platt scaling, perché ha due soli parametri
- **C.** Nessuno: con 200 esempi le probabilità sono già giuste

<details>
<summary>Risposta</summary>

**B.** Pochi parametri si stimano con pochi dati. L'isotonic con 100 esempi, nella lezione, peggiora anche l'AUC.

</details>

**4. Perché non calibri sugli stessi dati con cui hai addestrato il modello?**

- **A.** Perché ci vuole troppo tempo
- **B.** Perché la legge lo vieta
- **C.** Perché lì il modello è più sicuro di quanto sarà sui dati nuovi

<details>
<summary>Risposta</summary>

**C.** Sugli esempi già visti i punteggi sono troppo buoni. La correzione va imparata su dati messi da parte.

</details>

**5. L'ECE di un modello è 0,07, misurato su 100 casi. Che cosa concludi?**

- **A.** Che è mal calibrato
- **B.** Quasi niente: su 100 casi anche un modello perfetto dà circa 0,07
- **C.** Che è perfetto

<details>
<summary>Risposta</summary>

**B.** Con pochi casi per fascia le frequenze ballano da sole. Prima di giudicare, servono migliaia di esempi.

</details>

## Per approfondire

- [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [imbalanced-learn: User guide](https://imbalanced-learn.org/stable/user_guide.html)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)

---

[← 17. Precision, recall e le altre metriche](../17-classification-metrics/README.it.md) &nbsp;·&nbsp; [19. Feature engineering: dare al modello le domande giuste →](../19-feature-engineering/README.it.md)
