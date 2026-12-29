[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Regressione logistica: dalla probabilità alla decisione

Questo pagamento è una frode? Trasformi un punteggio in una probabilità, addestri il modello da zero e scopri che la soglia giusta non è 0,5: dipende da quanto costa sbagliare.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/12-logistic-regression/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/logistic-regression)

## A cosa serve

Alle 3:12 di notte arriva un pagamento da 890 euro, da un telefono mai visto prima. È il cliente in vacanza o qualcuno che gli ha rubato la carta? Hai mezzo secondo per decidere: approvare o bloccare.

Molte decisioni di un'azienda hanno questa forma: sì o no. Concedere un prestito, richiamare un cliente, mandare un campione a un secondo esame. Si parla di **classificazione binaria**, perché le risposte possibili sono due.

La **regressione logistica** è il primo modello da provare. Il nome inganna: non prevede un numero qualsiasi, come la regressione lineare, ma una **probabilità**. "Questo pagamento è una frode al 33%". È veloce, si spiega facilmente e, con buone feature, è ancora oggi difficile da battere. Per di più è il mattone delle reti neurali: un neurone con la sigmoide è esattamente una regressione logistica.

Ma una probabilità non è ancora una decisione. Se blocchi solo sopra il 50% lasci passare quasi tutte le frodi, se blocchi tutto perdi i clienti. In questa lezione imparerai:

- a trasformare una somma pesata in una probabilità;
- a leggere i pesi senza farti ingannare;
- a scegliere la **soglia** in euro, non a sensazione;
- a coinvolgere una persona solo nei casi dubbi.

Ti servono la lezione precedente e quella su entropia e cross-entropy.

## Come funziona

### Perché non basta una retta

Segna 1 se il pagamento è una frode e 0 se è onesto. Potresti passare una retta tra questi punti, come nella lezione scorsa.

![Una retta e una curva a S sugli stessi pagamenti](figures/sigmoid.it.svg)

*In basso i pagamenti onesti, in alto le frodi. La retta esce dai limiti, la curva a S no.*

Per importi bassi la retta scende sotto lo 0%, per quelli alti supera il 100%. Non sono probabilità. Serve una curva che resti tra 0 e 1, e che cambi in fretta solo nella zona dubbia.

### Prima un punteggio, poi una probabilità

Il modello lavora in due passaggi. Prima calcola un **punteggio**, con la solita somma pesata:

$$
z = b + w_1 x_1 + w_2 x_2 + \dots
$$

$z$ può essere qualunque numero: molto negativo vuol dire "tranquillo", molto positivo "sospetto". Poi la **sigmoide** lo porta tra 0 e 1:

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

$\sigma$ si legge "sigma". Con $z = 0$ si ha $e^0 = 1$, quindi $p = 1/2$. Con $z = 4$ si ha $e^{-4} \approx 0{,}018$, quindi $p \approx 0{,}98$. Con $z = -4$ esce 0,018.

### Gli odds: ragionare come chi scommette

C'è un modo utile di leggere $z$. Gli **odds** sono il rapporto tra la probabilità che una cosa succeda e quella che non succeda:

$$
\text{odds} = \frac{p}{1 - p}
$$

Se la probabilità è 75%, gli odds sono $0{,}75 / 0{,}25 = 3$: "tre a uno". Con un po' di passaggi si scopre che $\ln(\text{odds}) = z$. Il punteggio è dunque il **logaritmo degli odds**, che in inglese si chiama *logit*.

Da qui si capiscono i pesi. Se una feature aumenta di 1, $z$ aumenta di $w$, e gli odds si **moltiplicano** per $e^w$. Un peso di 1,65 vuol dire odds moltiplicati per 5,2.

![La probabilità di frode con un dispositivo noto e uno nuovo](figures/devices.it.svg)

*Un dispositivo nuovo moltiplica sempre gli odds per lo stesso numero. In probabilità, invece, l'aumento dipende da dove ti trovi.*

Attenzione: moltiplicare gli odds per 5 **non** vuol dire moltiplicare la probabilità per 5. Da 0,8% si passa a 4%, da 8,5% a 33%, da 99% a 99,8%.

### Una loss per le probabilità

Come si capisce se una probabilità è buona? La risposta è la **cross-entropy**, che hai già incontrato. Se il pagamento era una frode e avevi detto 90%, la penalità è piccola. Se avevi detto 1%, è enorme:

$$
L = -\frac{1}{n}\sum_{i=1}^{n}\Big[\,y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\Big]
$$

Sembra complicata, ma per ogni esempio sopravvive un solo pezzo. Se $y_i = 1$ il secondo si annulla e resta $-\ln p_i$. Se $y_i = 0$ resta $-\ln(1 - p_i)$. In entrambi i casi è *meno il logaritmo della probabilità data alla risposta giusta*.

![La penalità in base alla probabilità data alla risposta giusta](figures/penalty.it.svg)

*Al 90% paghi 0,11, al 50% 0,69, all'1% 4,61. Chi è sicuro e sbaglia paga carissimo.*

Il gradiente è lo stesso, comodissimo, della lezione sulla cross-entropy:

$$
\frac{\partial L}{\partial w} = \frac{1}{n}\,X^\top (p - y)
$$

cioè "previsione meno verità", pesata per le feature. Qui una formula diretta come quella della regressione lineare non esiste, quindi serve il gradient descent. C'è però una buona notizia: la loss è **convessa**, cioè ha la forma di una ciotola. Il minimo è uno solo, da qualunque punto si parta.

### Dalla probabilità alla decisione

Il modello dice "33%". Blocchi? Dipende da quanto costano i due errori possibili:

| | Era onesto | Era una frode |
|---|---|---|
| **Blocchi** | Falso positivo: cliente infastidito, 5 € | Bene |
| **Approvi** | Bene | Falso negativo: frode pagata, 100 € |

Ragioniamo sul costo medio. Se blocchi, sbagli con probabilità $1 - p$ e paghi 5. Se approvi, sbagli con probabilità $p$ e paghi 100. Conviene bloccare quando il primo costo è più basso del secondo:

$$
(1 - p)\cdot C_{FP} < p \cdot C_{FN}
\quad\Longrightarrow\quad
p > \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{5}{105} \approx 0{,}048
$$

$C_{FP}$ è il costo di un falso positivo, $C_{FN}$ quello di un falso negativo. La **soglia** giusta è quindi circa il 5%, non il 50%. Il 50% va bene solo quando i due errori costano uguale.

![Il costo al variare della soglia](figures/threshold.it.svg)

*A 0,5 il costo è il doppio che a 0,06. A sinistra del minimo si risale: bloccando tutti si perdono clienti.*

La formula funziona se le probabilità sono **calibrate**, cioè se tra i pagamenti a cui il modello dà il 5% le frodi sono davvero il 5%. La regressione logistica di solito lo è, altri modelli molto meno. Ne parleremo nel prossimo modulo. Se non ti fidi, prova tante soglie su dati che il modello non ha visto e tieni la meno costosa.

### Due soglie sono meglio di una

Tra "sicuramente onesto" e "sicuramente frode" c'è una zona grigia. Lì conviene far decidere una persona:

![Le tre zone create da due soglie](figures/zones.it.svg)

*Sotto 0,07 si approva, sopra 0,13 si blocca, nel mezzo guarda una persona.*

Anche la persona costa, e può controllare solo un certo numero di casi al giorno. La larghezza della zona di mezzo dipende da questo, non dalla matematica.

### E se le classi sono più di due?

Se devi scegliere tra "frode", "errore del cliente" e "tutto regolare", calcoli un punteggio per ogni classe e li passi alla **softmax**, che li trasforma in probabilità con somma 1. La loss resta la cross-entropy. Con due sole classi, la softmax e la sigmoide danno lo stesso risultato.

## Scriviamo il codice

### Passo 1: dal punteggio alla probabilità

```python
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))

print("score  probability   odds")
for z in (-4, -2, 0, 1, 2, 4):
    p = sigmoid(z)
    print(f"{z:5d}  {p:11.3f}  {p / (1 - p):5.2f}")
```
```text
score  probability   odds
   -4        0.018   0.02
   -2        0.119   0.14
    0        0.500   1.00
    1        0.731   2.72
    2        0.881   7.39
    4        0.982  54.60
```

Da 0 a 1 la probabilità sale di 23 punti, da 2 a 4 solo di 10. Vicino agli estremi serve un punteggio molto più alto per spostare la probabilità di poco. Gli odds, invece, si moltiplicano sempre per 2,72 a ogni unità: è $e$.

### Passo 2: i pagamenti

Generiamo pagamenti finti in cui conosciamo i pesi veri: 1,2 per l'importo, 0,1 per l'ora, 1,8 per il dispositivo nuovo. `rng.random(n) < p` è vero con probabilità `p`: così la frode resta un evento casuale, come nella realtà.

I gruppi di dati sono tre. Quello in più, la **validation**, serve a scegliere la soglia senza toccare il test.

```python
rng = np.random.default_rng(0)

def make(n):
    amount = rng.normal(size=n)                            # standardised amount of the payment
    hour = rng.normal(size=n)                              # standardised hour of the day
    new_device = rng.integers(0, 2, n)                     # 1 if never seen before
    score = -5 + 1.2 * amount + 0.1 * hour + 1.8 * new_device
    return np.c_[amount, hour, new_device], (rng.random(n) < sigmoid(score)).astype(float)

Xtr, ytr = make(8000)                                      # to learn
Xva, yva = make(4000)                                      # to choose the threshold
Xte, yte = make(4000)                                      # for the final check
print(f"frauds: {ytr.mean():.1%} of the payments")
```
```text
frauds: 4.3% of the payments
```

Le frodi sono poco più di 4 su 100. Ricordatelo: un modello che dice sempre "onesto" avrebbe quasi il 96% di accuracy.

### Passo 3: l'addestramento

Si parte con tutti i pesi a zero, cioè dando il 50% a ogni pagamento. A ogni step si calcola "previsione meno verità" e si corregge.

```python
def loss(p, y): return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

w, b = np.zeros(3), 0.0
for step in range(2001):
    p = sigmoid(Xtr @ w + b)
    if step in (0, 10, 100, 500, 2000):
        print(f"step {step:4d}: loss {loss(p, ytr):.4f}")
    error = p - ytr                                        # prediction minus truth
    w -= 0.5 * Xtr.T @ error / len(ytr)
    b -= 0.5 * error.mean()
```
```text
step    0: loss 0.6931
step   10: loss 0.2639
step  100: loss 0.1611
step  500: loss 0.1427
step 2000: loss 0.1405
```

La prima loss è 0,6931, cioè $\ln 2$: è quanto paga chi tira una moneta. Se nel tuo codice la prima loss è molto diversa, c'è un errore prima ancora di cominciare.

### Passo 4: leggere i pesi

```python
print("weights         ", w.round(2), " intercept", round(b, 2))
print("odds multiplier ", np.exp(w).round(2))
for amount, new in [(0, 0), (0, 1), (2, 0), (2, 1)]:
    p = sigmoid(np.array([amount, 0, new]) @ w + b)
    print(f"amount {amount:+d}, new device {new}: probability of fraud {p:.1%}")
```
```text
weights          [1.22 0.1  1.65]  intercept -4.83
odds multiplier  [3.4  1.1  5.22]
amount +0, new device 0: probability of fraud 0.8%
amount +0, new device 1: probability of fraud 4.0%
amount +2, new device 0: probability of fraud 8.5%
amount +2, new device 1: probability of fraud 32.6%
```

Il modello ha ritrovato i pesi veri con buona approssimazione: 1,22 invece di 1,2, 1,65 invece di 1,8. Con più dati si avvicinerebbe ancora.

Un dispositivo nuovo moltiplica gli odds per 5,2. L'ora del giorno conta pochissimo: 1,1. Guarda però le ultime quattro righe: per lo stesso dispositivo nuovo la probabilità sale di 3 punti se l'importo è normale, di 24 se è alto.

### Passo 5: la soglia, in euro

`cost` conta i due tipi di errore e li moltiplica per quanto costano. Il simbolo `~` inverte vero e falso: `~block` vuol dire "non bloccato". Proviamo 90 soglie sulla validation e teniamo la migliore.

```python
COST_FP, COST_FN = 5, 100                                  # honest payment blocked, fraud missed

def cost(p, y, threshold):
    block = p >= threshold
    return (block & (y == 0)).sum() * COST_FP + (~block & (y == 1)).sum() * COST_FN

pva, pte = sigmoid(Xva @ w + b), sigmoid(Xte @ w + b)
grid = np.linspace(0.01, 0.9, 90)
best = grid[np.argmin([cost(pva, yva, t) for t in grid])]  # chosen on the validation set
print(f"formula {COST_FP / (COST_FP + COST_FN):.3f}, best on validation {best:.3f}")
for t in (0.5, best):
    accuracy = ((pte >= t) == yte).mean()
    print(f"threshold {t:.2f}: accuracy {accuracy:.1%}, cost {cost(pte, yte, t):,} euros")
```
```text
formula 0.048, best on validation 0.060
threshold 0.50: accuracy 96.1%, cost 15,215 euros
threshold 0.06: accuracy 81.8%, cost 7,545 euros
```

La formula dice 0,048, la ricerca 0,06: sono vicine, segno che le probabilità sono affidabili.

Ora confronta le ultime due righe. Con la soglia a 0,5 l'accuracy è più alta di 14 punti, e il costo è **il doppio**. Chi guarda solo l'accuracy sceglie il modello che fa perdere più soldi.

### Passo 6: chiedere a una persona

Un controllo manuale costa 2 euro, e l'ufficio riesce a guardare al massimo il 10% dei pagamenti. Proviamo tutte le coppie di soglie che rispettano questo limite.

```python
REVIEW, CAPACITY = 2, 0.10                              # 2 euros per check, 10% of payments at most

def cost_with_people(p, y, low, high):
    block, review = p >= high, (p >= low) & (p < high)
    money = (block & (y == 0)).sum() * COST_FP + (~block & ~review & (y == 1)).sum() * COST_FN
    return money + review.sum() * REVIEW, review.mean()

options = [(*cost_with_people(pva, yva, a, c), a, c)
           for a in grid for c in grid if a <= c]
_, _, low, high = min(o for o in options if o[1] <= CAPACITY)
total, share = cost_with_people(pte, yte, low, high)
print(f"approve below {low:.2f}, block above {high:.2f}, ask a person in between")
print(f"cost {total:,} euros, {share:.1%} of the payments checked by a person")
```
```text
approve below 0.07, block above 0.13, ask a person in between
cost 6,647 euros, 9.4% of the payments checked by a person
```

Il costo scende da 7.545 a 6.647 euro, controllando a mano meno di un pagamento su dieci. Qui supponiamo che la persona non sbagli mai: nella realtà misura anche i suoi errori.

### Passo 7: quando il rischio ha la forma di una U

Gli incidenti d'auto sono più frequenti tra i guidatori giovanissimi e tra i molto anziani. Diamo al modello prima solo l'età, poi anche il suo quadrato.

```python
def train(X, y, steps=3000, lr=0.5):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        error = sigmoid(X @ w + b) - y
        w, b = w - lr * X.T @ error / len(y), b - lr * error.mean()
    return lambda new: sigmoid(new @ w + b)

age = rng.uniform(-1, 1, 6000)                             # -1 is 18 years old, +1 is 90
accident = (rng.random(6000) < sigmoid(-3 + 4 * age ** 2)).astype(float)
half = slice(0, 3000), slice(3000, None)
for name, X in {"age": age[:, None], "age and age squared": np.c_[age, age ** 2]}.items():
    f = train(X[half[0]], accident[half[0]])
    p = f(X[half[1]])
    at = [np.abs(age[half[1]] - a).argmin() for a in (-1, 0, 1)]
    print(f"{name:20s} loss {loss(p, accident[half[1]]):.4f}, risk at 18, 54, 90: {p[at].round(2)}")
```
```text
age                  loss 0.5264, risk at 18, 54, 90: [0.24 0.21 0.19]
age and age squared  loss 0.4143, risk at 18, 54, 90: [0.75 0.05 0.7 ]
```

Con la sola età il modello dice che il rischio è circa il 20% per tutti: per lui l'età è inutile. Con il quadrato trova 75% a 18 anni, 5% a 54 e 70% a 90.

![Con la sola età il modello non sa disegnare una U](figures/u-shape.it.svg)

*Ogni punto blu è la frequenza vera degli incidenti in una fascia d'età.*

È la stessa lezione dei residui: il modello lineare è semplice, quindi la forma giusta devi suggerirgliela tu.

Per eseguirlo: `python learn.py run 12`.

## In produzione

### Con scikit-learn

`LogisticRegression` addestra il modello, `TunedThresholdClassifierCV` cerca la soglia che rende massimo il punteggio che gli dai. Noi gli diamo il costo con il segno meno.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def money_saved(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return -(5 * fp + 100 * fn)

model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
tuned = TunedThresholdClassifierCV(model, scoring=make_scorer(money_saved), cv=5)
tuned.fit(X_train, y_train)
print("threshold:", tuned.best_threshold_)
```

Una particolarità: `C` è l'**inverso** della penalità. Un `C` piccolo frena di più i pesi.

### I costi li decide chi conosce il lavoro

La parte più difficile non è il codice, è riempire la tabella dei costi. Parlane con chi gestisce i reclami, con l'amministrazione, con il servizio clienti. Tre consigli:

- chiedi una stima a più persone e guarda come cambia la soglia tra la più bassa e la più alta;
- se la decisione cambia poco, non perdere tempo a raffinare i numeri;
- rivedi i costi ogni tre mesi: cambiano più spesso del modello.

A volte il costo dipende dal singolo caso. Una frode da 2.000 euro non vale quanto una da 20. In quel caso la soglia diventa diversa per ogni pagamento: $C_{FP} / (C_{FP} + \text{importo})$.

### Spiegare una decisione

Il punteggio è una somma, quindi puoi mostrare i pezzi: "importo +2,4, dispositivo nuovo +1,7, ora +0,1". Ordinali dal più grande e hai una spiegazione che un cliente può capire. In settori come il credito dare una motivazione è spesso un obbligo di legge.

### Che cosa salvare per ogni decisione

La probabilità, la soglia in vigore in quel momento, la versione del modello e l'esito vero, quando arriva. Senza la probabilità non potrai mai provare una soglia diversa sui casi del passato.

## Errori tipici

**Lasci la soglia a 0,5 perché è quella predefinita.** Il metodo `predict` di scikit-learn usa 0,5 senza dirtelo. Usa `predict_proba` e decidi tu.

**Bilanci le classi e poi ti fidi delle probabilità.** Se copi le frodi finché sono metà dei dati, il modello crede che una frode su due sia normale e le sue probabilità si gonfiano. Meglio lasciare i dati come sono e spostare la soglia.

**Una feature separa le classi alla perfezione.** Il peso cresce all'infinito, perché più è grande più la loss scende. Quasi sempre è un campanello d'allarme: stai usando un'informazione che al momento della decisione non avresti, come "pagamento rimborsato".

**Leggi un peso come importanza.** Un peso di 0,001 sul reddito in euro può contare più di uno da 2 su una feature che vale 0 o 1. Confronta i pesi solo dopo aver standardizzato.

**Scegli la soglia sul test set.** È una scelta come le altre: si fa sulla validation. Il test serve per misurare una volta sola il risultato finale.

**Dimentichi che bloccare cambia i dati.** Se blocchi un pagamento non saprai mai se era davvero una frode. Dopo un anno il modello impara solo da ciò che ha approvato. Lascia passare apposta una piccola quota casuale di casi dubbi, se il rischio lo permette.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Classificazione binaria | Scegliere tra due risposte, per esempio frode o no |
| Sigmoide | La curva a S che porta qualsiasi numero tra 0 e 1 |
| Odds | Probabilità che succeda divisa per probabilità che non succeda |
| Logit | Il logaritmo degli odds, cioè il punteggio prima della sigmoide |
| Cross-entropy | La loss per le probabilità: punisce chi è sicuro e sbaglia |
| Convessa | A forma di ciotola, con un solo minimo |
| Soglia | La probabilità da cui in poi si agisce |
| Falso positivo | Allarme per un caso innocuo |
| Falso negativo | Un caso grave che non è stato visto |
| Accuracy | La percentuale di risposte giuste, qualunque sia l'errore |
| Calibrato | Un modello le cui probabilità corrispondono alle frequenze vere |
| Validation set | I dati su cui si fanno le scelte, come la soglia |
| Softmax | La versione della sigmoide per più di due classi |

## Esercizio: Dal modello alla decisione meno costosa

Costruisci un classificatore e usalo per decidere spendendo il meno possibile.

- **`sigmoid`** deve funzionare anche con numeri enormi. La formula solita, con `z = -1000`, calcola `e^1000` e il computer si arrende. *Suggerimento: per i numeri negativi usa la forma equivalente `e^z / (1 + e^z)`.*
- **`fit`** addestra il modello con il **metodo di Newton**. Il gradient descent conosce solo la pendenza; Newton usa anche la curvatura (la matrice *Hessian*) e arriva in una ventina di passi invece che in migliaia. Le due formule sono nella docstring. *Suggerimento: a ogni passo togli ai pesi `np.linalg.solve(H, gradiente)`.*
- **`optimal_threshold`** è la formula della lezione.
- **`expected_cost`** calcola il costo medio per caso con una certa soglia. *Suggerimento: usa `np.where` due volte, una per ogni tipo di errore.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 12
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Il punteggio di un pagamento è $z = -1$. Calcola probabilità e odds con una calcolatrice, poi controlla con il passo 1. *Suggerimento: $e^{1} \approx 2{,}718$.*
2. **Cambia i costi.** Quale soglia suggerisce la formula se un falso positivo costa 50 euro e un falso negativo 50? E se costa 1 euro contro 1.000? Controlla con il passo 5. *Suggerimento: nel secondo caso allarga la griglia verso lo zero.*
3. **Importi veri.** Aggiungi a ogni pagamento un importo in euro e fai pagare a ogni frode non bloccata il suo importo. Confronta una soglia unica con una soglia per pagamento. *Suggerimento: usa `np.where` per calcolare il costo riga per riga.*
4. **Un'interazione.** Forse un importo alto è sospetto solo se il dispositivo è nuovo. Aggiungi la colonna `amount * new_device`, riaddestra e guarda il suo peso. *Suggerimento: nei nostri dati finti non dovrebbe servire. Poi cambia `make` in modo che serva.*

**Hai finito quando** hai scelto una decisione sì/no che conosci, hai chiesto a tre persone quanto costano i due errori e sai mostrare come cambia la soglia con le tre stime.

## Mettiti alla prova

**1. Perché non si usa una retta per prevedere un sì o un no?**

- **A.** Perché è troppo lenta
- **B.** Perché può restituire valori sotto lo 0% o sopra il 100%, che non sono probabilità
- **C.** Perché funziona solo con una feature

<details>
<summary>Risposta</summary>

**B.** La sigmoide risolve il problema: prende qualunque numero e lo porta tra 0 e 1.

</details>

**2. Il peso della feature "dispositivo nuovo" è 1,65, e l'esponenziale di 1,65 fa circa 5,2. Che cosa vuol dire?**

- **A.** Che la probabilità di frode sale di 5,2 punti
- **B.** Che la frode è sicura
- **C.** Che gli odds di frode si moltiplicano per circa 5

<details>
<summary>Risposta</summary>

**C.** I pesi agiscono sugli odds. L'effetto sulla probabilità dipende da dove si parte: dallo 0,8% si arriva al 4%, dall'8,5% al 33%.

</details>

**3. Bloccare un pagamento onesto costa 5 euro, lasciar passare una frode ne costa 100. Da quale probabilità in poi conviene bloccare?**

- **A.** Dal 50%
- **B.** Da circa il 5%
- **C.** Dal 95%

<details>
<summary>Risposta</summary>

**B.** La soglia è 5 / (5 + 100), circa 0,048. Se un errore costa venti volte l'altro, basta un sospetto.

</details>

**4. Con la soglia a 0,5 l'accuracy è del 96,1%, con 0,06 è dell'81,8%. Quale scegli per l'antifrode?**

- **A.** 0,06, perché dimezza il costo degli errori
- **B.** 0,5, perché l'accuracy è più alta
- **C.** Fa lo stesso

<details>
<summary>Risposta</summary>

**A.** L'accuracy conta tutti gli errori allo stesso modo. Con frodi rare, un modello che non blocca quasi nulla ha un'accuracy altissima e ti fa perdere soldi.

</details>

**5. Gli incidenti sono frequenti tra i più giovani e tra i più anziani. Il modello usa solo l'età e non vede niente. Che cosa fai?**

- **A.** Aumenti il learning rate
- **B.** Raccogli dieci volte più dati
- **C.** Aggiungi una colonna con l'età al quadrato

<details>
<summary>Risposta</summary>

**C.** Il punteggio è una somma pesata, quindi con la sola età può solo salire o scendere. Con il quadrato può disegnare una U.

</details>

## Per approfondire

- [scikit-learn: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Google: Classification crash course](https://developers.google.com/machine-learning/crash-course/classification)
- [MLU-Explain: Logistic Regression](https://mlu-explain.github.io/logistic-regression/)

---

[← 11. Regressione lineare: prevedere un numero](../11-linear-regression/README.it.md) &nbsp;·&nbsp; [13. Alberi decisionali, random forest e gradient boosting →](../13-gradient-boosting/README.it.md)
