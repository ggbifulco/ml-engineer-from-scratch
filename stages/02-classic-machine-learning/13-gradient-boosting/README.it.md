[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Alberi decisionali, random forest e gradient boosting

Una serie di domande a risposta sì o no, ripetuta centinaia di volte: è il metodo da battere quando i dati stanno in una tabella. Lo costruisci da zero, un albero alla volta.

[English](README.md) · Italiano &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/13-gradient-boosting/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/gradient-boosting)

## A cosa serve

Hai una tabella di clienti: età, reddito, città, data dell'ultimo acquisto, numero di reclami. Vuoi prevedere quanto spenderà ciascuno il mese prossimo. Con la regressione lineare dovresti decidere tu quali colonne elevare al quadrato, quali moltiplicare tra loro, come scalarle.

Gli **alberi decisionali** se la cavano da soli. Ragionano come farebbe una persona esperta: "Guadagna più di 21.000 euro? Ha figli? Ha comprato nell'ultimo mese?". Ogni risposta porta a un'altra domanda, fino a una stima.

Un albero da solo non è un granché. Ma se ne metti insieme centinaia nel modo giusto ottieni il **gradient boosting**, che da anni è il metodo da battere sui dati in tabella. Non serve scalare le colonne, trova da solo soglie e combinazioni, e con le librerie moderne si addestra in pochi secondi. Molto spesso vince anche contro le reti neurali.

In questa lezione imparerai:

- come un albero sceglie le domande;
- perché un albero troppo profondo impara a memoria;
- due modi di unire tanti alberi: la **random forest** e il **boosting**;
- quando fermarsi, e in quali casi questo metodo sbaglia sempre.

Ti basta aver letto la lezione sulla regressione lineare.

## Come funziona

### Un albero di domande

Ecco un albero che stima la spesa mensile di un cliente:

![Un albero decisionale](figures/tree.it.svg)

*Si parte dall'alto. Un cliente con 30.000 euro di reddito e due figli finisce nella foglia da 38 euro.*

I riquadri con le domande si chiamano **nodi**, quelli in fondo **foglie**. La **profondità** è il numero massimo di domande tra la cima e una foglia: qui 2. La risposta di una foglia è semplicissima: la **media** dei clienti del training set che ci sono finiti dentro.

### Quale domanda fare?

Prendiamo sei clienti e una sola colonna, il reddito. Una buona domanda li divide in due gruppi in cui le persone si somigliano. Per misurare quanto un gruppo è disomogeneo sommiamo le distanze dalla media, al quadrato:

$$
S(\text{gruppo}) = \sum_{i \in \text{gruppo}} (y_i - \bar{y})^2
$$

Il simbolo $\in$ si legge "che appartiene a". Se tutti spendono uguale, $S$ vale zero. Per ogni soglia possibile si calcola $S(\text{sinistra}) + S(\text{destra})$, e vince la soglia con la somma più piccola.

![La domanda migliore divide i clienti in due gruppi omogenei](figures/split.it.svg)

*Senza domande la somma era 672. Dopo "reddito fino a 21.000?" scende a 10.*

Con più colonne si ripete la ricerca su ognuna e si tiene la soglia migliore in assoluto. Poi si ricomincia da capo dentro ciascun gruppo. Questo metodo si chiama *greedy*, cioè goloso: a ogni passo prende la scelta che conviene subito, senza chiedersi se più avanti ce ne sarebbe una migliore.

Se devi prevedere una categoria invece di un numero, cambia solo la misura: si usano l'entropia, che conosci, oppure l'indice di **Gini**, che è molto simile e più veloce da calcolare.

### L'albero che sa tutto a memoria

Continuando a dividere, prima o poi ogni cliente resta da solo nella sua foglia. L'errore sul training set è zero. Hai costruito un elenco telefonico, non un modello.

![L'errore al crescere della profondità](figures/depth.it.svg)

*Sul training l'errore scende sempre. Sulla validation si ferma intorno alla profondità 8 e poi risale piano.*

Ci sono dei freni: una profondità massima, un numero minimo di esempi per foglia. Resta però un secondo difetto. Gli alberi sono **instabili**: togli dieci righe e la prima domanda può cambiare, e con lei tutto ciò che viene sotto.

### Primo rimedio: chiedere a tanti e fare la media

Se chiedi a una persona quanti fagioli ci sono in un barattolo, sbaglia di molto. Se fai la media di cento risposte, ti avvicini parecchio, perché gli errori in eccesso e in difetto si compensano. Funziona a una condizione: che le persone non si copino.

La **random forest** fa così con gli alberi. Per renderli diversi tra loro usa due trucchi:

- ogni albero vede un **bootstrap** dei dati, cioè righe estratte a caso con ripetizione, come nella lezione sulla statistica. Questo si chiama *bagging*;
- a ogni nodo può scegliere solo tra alcune colonne prese a caso.

Se ogni albero ha un errore con varianza $\sigma^2$ e due alberi qualsiasi hanno errori con correlazione $\rho$ (si legge "ro"), la varianza della media di $m$ alberi è:

$$
\text{varianza} = \rho\,\sigma^2 + \frac{1 - \rho}{m}\,\sigma^2
$$

Il secondo pezzo sparisce aggiungendo alberi. Il primo no: resta lì finché gli alberi si somigliano. Ecco perché vale la pena di renderli diversi.

### Secondo rimedio: correggersi a turno

Il **boosting** segue l'idea opposta. Invece di tanti esperti indipendenti, una fila di principianti in cui ognuno sistema gli errori di chi l'ha preceduto.

![Random forest e gradient boosting a confronto](figures/two-ways.it.svg)

*Nella foresta gli alberi non si parlano. Nel boosting ognuno parte da dove è arrivato il precedente.*

1. La prima previsione è la media, uguale per tutti.
2. Calcoli i **residui**, cioè quanto manca alla risposta giusta.
3. Addestri un piccolo albero a prevedere i residui.
4. Aggiungi la sua risposta a quella precedente, ma solo in parte.
5. Torni al punto 2.

In formula, al turno $m$:

$$
F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)
$$

$F_{m-1}$ è il modello costruito finora, $h_m$ è l'albero nuovo, $\eta$ ("eta") è il **learning rate**, di solito tra 0,03 e 0,1. Un cliente spende 50 euro e la previsione è 30: il residuo è 20. L'albero dice "+20", ma con $\eta = 0{,}1$ si aggiungono solo 2 euro. Passi piccoli, tanti passi.

![Il boosting si avvicina ai dati un albero alla volta](figures/stages.it.svg)

*Con un albero solo la linea è quasi piatta. Con 60 segue la curva, a gradini.*

### Perché si chiama "gradient"

Ricordi il gradient descent? Si calcola in che direzione scende la loss e si fa un passo. Se la loss è $\frac{1}{2}(y - F)^2$, la sua derivata rispetto alla previsione $F$ è:

$$
\frac{\partial}{\partial F}\,\frac{1}{2}(y - F)^2 = -(y - F)
$$

cioè il residuo con il segno meno. Aggiungere un albero che imita i residui è quindi un passo di gradient descent, fatto sulle *previsioni* invece che sui pesi. È utile saperlo per un motivo pratico: cambiando la loss cambia solo che cosa deve imitare l'albero. Con la cross-entropy, per esempio, imita $y - p$, e lo stesso algoritmo diventa un classificatore.

### Quando fermarsi

A differenza della foresta, il boosting può andare in overfitting: se continui, gli ultimi alberi inseguono il rumore. Si usa l'**early stopping**: a ogni albero misuri l'errore sulla validation, e se per un po' non migliora ti fermi e torni al punto migliore.

![L'early stopping](figures/stopping.it.svg)

*Sul training l'errore continua a scendere, sulla validation si è fermato da un pezzo.*

| | Random forest | Gradient boosting |
|---|---|---|
| Alberi | Profondi, indipendenti | Piccoli, in sequenza |
| Che cosa riduce | L'instabilità | L'errore che resta |
| Più alberi | Non fanno male | A un certo punto peggiorano |
| Da regolare | Quasi niente | Learning rate, profondità, stop |
| Quando sceglierlo | Per un buon risultato subito | Per il risultato migliore |

## Scriviamo il codice

### Passo 1: provare tutte le domande

Per ogni soglia a metà tra due redditi vicini calcoliamo quanto sono disomogenei i due gruppi.

```python
import numpy as np

income = np.array([12, 15, 18, 24, 30, 45])                # thousands of euros a year
spend = np.array([10, 12, 11, 30, 32, 34])                 # euros a month in the shop

def spread(y): return ((y - y.mean()) ** 2).sum()          # squared distance from the group's mean

print(f"no question: spread {spread(spend):.0f}")
for t in (income[1:] + income[:-1]) / 2:                   # halfway between neighbours
    left, right = spend[income <= t], spend[income > t]
    print(f"income up to {t:4.1f}? spread {spread(left):5.1f} + {spread(right):5.1f}"
          f" = {spread(left) + spread(right):5.1f}")
```
```text
no question: spread 672
income up to 13.5? spread   0.0 + 512.8 = 512.8
income up to 16.5? spread   2.0 + 338.8 = 340.8
income up to 21.0? spread   2.0 +   8.0 =  10.0
income up to 27.0? spread 272.8 +   2.0 = 274.8
income up to 37.5? spread 484.0 +   0.0 = 484.0
```

La soglia 21 vince nettamente: da 672 si scende a 10.

### Passo 2: un albero completo

`best_split` fa la stessa ricerca su tutte le colonne, ma senza ricalcolare le medie ogni volta. Il trucco è un'identità: $\sum (y_i - \bar{y})^2 = \sum y_i^2 - \frac{(\sum y_i)^2}{n}$. Bastano quindi due **somme progressive**, che `cumsum` calcola in un colpo solo.

`grow` è **ricorsiva**, cioè chiama se stessa: trova la domanda, divide le righe e costruisce un albero più piccolo per ogni parte. Si ferma quando finisce la profondità o quando restano pochi esempi. Il risultato è una tupla `(colonna, soglia, ramo sì, ramo no)`, oppure un numero se è una foglia.

```python
def best_split(X, y, min_leaf):
    best = (spread(y) - 1e-9, None, None)                  # a split must beat no split
    n = len(y)
    left_n = np.arange(1, n)                               # how many rows go to the left
    for j in range(X.shape[1]):
        order = X[:, j].argsort()
        x, s = X[order, j], y[order]
        sums, squares = s.cumsum(), (s ** 2).cumsum()      # running totals: no need to recompute
        left = squares[:-1] - sums[:-1] ** 2 / left_n
        right = squares[-1] - squares[:-1] - (sums[-1] - sums[:-1]) ** 2 / (n - left_n)
        allowed = (x[1:] > x[:-1]) & (left_n >= min_leaf) & (n - left_n >= min_leaf)
        total = np.where(allowed, left + right, np.inf)
        i = total.argmin()
        if total[i] < best[0]:
            best = (total[i], j, (x[i] + x[i + 1]) / 2)
    return best[1], best[2]

def grow(X, y, depth, min_leaf=5):
    column = None
    if depth and len(y) >= 2 * min_leaf:                   # may we still ask a question?
        column, threshold = best_split(X, y, min_leaf)
    if column is None:
        return y.mean()                                    # a leaf: the answer is an average
    left = X[:, column] <= threshold
    return (column, threshold, grow(X[left], y[left], depth - 1, min_leaf),
            grow(X[~left], y[~left], depth - 1, min_leaf))

def predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    column, threshold, yes, no = tree
    left = X[:, column] <= threshold
    out = np.empty(len(X))
    out[left], out[~left] = predict(yes, X[left]), predict(no, X[~left])
    return out

column, threshold, yes, no = grow(income[:, None], spend, depth=1, min_leaf=1)
print(f"column {column}, threshold {threshold}: if yes {yes}, if no {no}")
```
```text
column 0, threshold 21.0: if yes 11.0, if no 32.0
```

È lo stesso risultato del passo 1, trovato da solo.

### Passo 3: quanto deve essere profondo?

Ora 3.000 righe e 5 colonne. Il valore vero dipende dalle prime tre: una curva sulla colonna 0, e la colonna 2 che conta **solo se** la colonna 1 è positiva. Le ultime due sono rumore. Nei dati c'è un errore casuale di 0,3, che nessuno può eliminare.

```python
rng = np.random.default_rng(0)
n = 3000
X = rng.uniform(-3, 3, (n, 5))                             # five columns, only three matter
y = 2 * np.sin(X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + rng.normal(0, 0.3, n)
tr, va, te = slice(0, 2000), slice(2000, 2500), slice(2500, None)
rmse = lambda p, part: np.sqrt(((p - y[part]) ** 2).mean())

for depth in (1, 3, 6, 9, 14):
    tree = grow(X[tr], y[tr], depth, min_leaf=1)
    print(f"depth {depth:2d}: error on training {rmse(predict(tree, X[tr]), tr):.3f}, "
          f"on validation {rmse(predict(tree, X[va]), va):.3f}")
```
```text
depth  1: error on training 1.357, on validation 1.385
depth  3: error on training 0.882, on validation 0.908
depth  6: error on training 0.421, on validation 0.530
depth  9: error on training 0.216, on validation 0.471
depth 14: error on training 0.065, on validation 0.492
```

A profondità 14 l'errore sul training è 0,065, meno del rumore presente nei dati: impossibile, a meno di impararli a memoria. Sulla validation infatti è peggiore che a profondità 9.

### Passo 4: sessanta alberi e una media

`rng.integers(0, n, n)` estrae `n` righe con ripetizione. Per tenere il codice corto usiamo solo il bootstrap, senza la scelta casuale delle colonne.

```python
def forest(X, y, trees=60, depth=12):
    grown = []
    for _ in range(trees):
        rows = rng.integers(0, len(y), len(y))             # a bootstrap sample
        grown.append(grow(X[rows], y[rows], depth, min_leaf=2))
    return lambda new: np.mean([predict(t, new) for t in grown], axis=0)

one = grow(X[tr], y[tr], 12, min_leaf=2)
many = forest(X[tr], y[tr])
print(f"one deep tree  {rmse(predict(one, X[va]), va):.3f}")
print(f"sixty averaged {rmse(many(X[va]), va):.3f}")
```
```text
one deep tree  0.490
sixty averaged 0.375
```

Gli alberi sono gli stessi, profondi e un po' pasticcioni. La media, da sola, toglie quasi un quarto dell'errore.

### Passo 5: il boosting

Il cuore è la riga `grow(X, y - p, ...)`: ogni albero impara `y - p`, cioè quello che manca ancora. `patience` dice quanti alberi senza miglioramenti siamo disposti ad aspettare.

```python
def boost(X, y, Xv, yv, rate=0.1, depth=3, max_trees=600, patience=25):
    base = y.mean()                                        # first guess: the mean for everybody
    p, pv = np.full(len(y), base), np.full(len(yv), base)
    trees, curve = [], []
    for _ in range(max_trees):
        tree = grow(X, y - p, depth, min_leaf=10)          # learn what is still wrong
        trees.append(tree)
        p += rate * predict(tree, X)
        pv += rate * predict(tree, Xv)
        curve.append((np.sqrt(((y - p) ** 2).mean()), np.sqrt(((yv - pv) ** 2).mean())))
        best = int(np.argmin([v for _, v in curve]))
        if len(trees) - 1 - best >= patience:              # no progress for a while: stop
            break
    trees = trees[:best + 1]
    return lambda new: base + rate * sum(predict(t, new) for t in trees), curve

model, curve = boost(X[tr], y[tr], X[va], y[va])
for k in (1, 10, 50, len(curve)):
    print(f"{k:3d} trees: training {curve[k - 1][0]:.3f}, validation {curve[k - 1][1]:.3f}")
```
```text
  1 trees: training 1.734, validation 1.737
 10 trees: training 0.963, validation 0.997
 50 trees: training 0.341, validation 0.410
168 trees: training 0.273, validation 0.361
```

Il primo albero cambia poco, perché usiamo solo un decimo della sua risposta. Dopo 50 la validation è a 0,41, alla fine a 0,36. Il modello conserva 143 alberi e butta via gli ultimi 25, che non sono serviti.

### Passo 6: chi vince, e che cosa ha usato

Confrontiamo tutti sul test set. Poi misuriamo l'importanza di ogni colonna in modo diretto: mescoliamo i suoi valori tra le righe, così diventa inutile, e guardiamo quanto peggiora l'errore. Si chiama **permutation importance**.

```python
Z = np.c_[np.ones(n), X]
line = Z @ np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0]
small = grow(X[tr], y[tr], 6, min_leaf=5)
print(f"linear regression {rmse(line[te], te):.3f}")
print(f"one tree          {rmse(predict(small, X[te]), te):.3f}")
print(f"random forest     {rmse(many(X[te]), te):.3f}")
print(f"boosting          {rmse(model(X[te]), te):.3f}   (nobody can go below 0.300)")

for j in range(5):                                         # shuffle one column at a time
    mixed = X[te].copy()
    mixed[:, j] = rng.permutation(mixed[:, j])
    print(f"column {j}: the error goes up by {rmse(model(mixed), te) - rmse(model(X[te]), te):.3f}")
```
```text
linear regression 1.214
one tree          0.467
random forest     0.375
boosting          0.349   (nobody can go below 0.300)
column 0: the error goes up by 1.725
column 1: the error goes up by 0.815
column 2: the error goes up by 1.177
column 3: the error goes up by -0.002
column 4: the error goes up by -0.002
```

La regressione lineare si ferma a 1,2: non può vedere né la curva né il "solo se". Il boosting arriva a 0,349, vicinissimo al limite di 0,3.

Le colonne 3 e 4 valgono circa zero: il modello ha capito da solo che erano rumore.

### Passo 7: il limite che nessuno può togliere

Vendite che crescono di 5 ogni mese. Il modello impara dai primi 36 mesi e prevede i 12 successivi.

```python
months = np.arange(48)[:, None].astype(float)
sales = 100 + 5 * months[:, 0] + rng.normal(0, 6, 48)      # it grows by 5 every month
known = slice(0, 36)
trend, _ = boost(months[known], sales[known], months[known], sales[known], max_trees=100)
print("real sales   ", sales[[30, 35, 40, 47]].round(0))
print("the trees say", trend(months[[30, 35, 40, 47]]).round(0))
```
```text
real sales    [250. 265. 297. 330.]
the trees say [253. 253. 253. 253.]
```

![Oltre i mesi visti il modello resta fermo](figures/extrapolate.it.svg)

*Nella zona colorata la linea è piatta, mentre le vendite continuano a salire.*

Una foglia può rispondere solo con medie di valori già visti. Il rimedio è cambiare la domanda: invece di "quanto venderemo?" chiedi "quanto venderemo **in più** rispetto al mese scorso?". Oppure togli prima la tendenza con una regressione lineare e lascia agli alberi quello che resta.

Per eseguirlo: `python learn.py run 13`.

## In produzione

### Le librerie vere

Le più usate sono **LightGBM**, **XGBoost** e **CatBoost**. scikit-learn ne ha una sua, senza installare altro. L'idea è quella che hai scritto tu, con tre aggiunte importanti:

- **istogrammi**: i valori di ogni colonna vengono raccolti in al massimo 255 fasce, quindi le soglie da provare sono poche e si va molto più veloci;
- **valori mancanti**: per ogni domanda il modello impara da che parte mandare chi non ha risposto;
- **categorie**: città o professioni si usano senza trasformarle a mano.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

model = HistGradientBoostingRegressor(
    learning_rate=0.05, max_iter=2000, max_leaf_nodes=31, min_samples_leaf=20,
    early_stopping=True, validation_fraction=0.15, n_iter_no_change=50,
    categorical_features="from_dtype", random_state=0)
model.fit(X_train, y_train)
print(model.n_iter_, "trees, R2", model.score(X_test, y_test))

result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)
```

### Quali parametri toccare, e in che ordine

| Parametro | Valore da cui partire | Che cosa cambia |
|---|---|---|
| Learning rate | 0,05 | Più basso vuol dire più alberi e un po' più di qualità |
| Numero di alberi | Alto, con early stopping | Lo decide la validation |
| Foglie per albero | 31 | Di più per relazioni complicate, di meno con pochi dati |
| Esempi minimi per foglia | 20 | Di più se i dati sono rumorosi |
| Quota di colonne per albero | 0,8 | Rende gli alberi più diversi |

Nella maggior parte dei progetti la differenza tra parametri buoni e ottimi è piccola. Una colonna nuova che porta informazione vera vale molto di più.

### Spiegare una previsione

La permutation importance dice che cosa conta in generale. Per spiegare *una* previsione si usano i **valori SHAP**: dividono la differenza rispetto alla media tra le colonne, per esempio "+12 per il reddito, −3 per l'età". Ricorda che raccontano che cosa ha usato il modello, non che cosa causa il fenomeno.

### Quando conviene altro

- **Immagini, audio, testo**: lì le reti neurali vincono, perché il significato non sta nelle singole colonne.
- **Pochissimi dati**, qualche decina di righe: una regressione con penalità è più prudente.
- **Quando devi superare i valori già visti**, come nelle tendenze.

## Errori tipici

**Usi un codice come feature.** Il numero di cliente non dice niente, ma un albero può costruire una domanda per ogni codice e imparare a memoria chi ha comprato. Sulle persone nuove non serve a nulla. Togli gli identificativi.

**Fai l'early stopping sul test set.** Il numero di alberi è una scelta, quindi il risultato sul test diventa troppo ottimista. Usa la validation.

**Ti fidi dell'importanza calcolata sul training.** Alcune librerie contano quante volte una colonna è stata usata per dividere: questo premia le colonne con tanti valori diversi, anche se sono rumore. Usa la permutation importance su dati nuovi.

**Due colonne gemelle sembrano entrambe inutili.** Se ne mescoli una, il modello si appoggia all'altra e l'errore non cambia. Mescolale insieme.

**Passi una settimana sui parametri.** Prima guarda gli errori più grandi, uno per uno. Di solito indicano un'informazione che manca.

**Dimentichi che i gradini sono gradini.** Un cliente con 20.999 euro di reddito e uno con 21.001 possono ricevere risposte diverse. Se devi giustificare le decisioni, pensaci prima. Molte librerie permettono di imporre che la previsione cresca sempre con una certa colonna (*monotonic constraints*).

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Albero decisionale | Una serie di domande sì/no che porta a una risposta |
| Nodo e foglia | Una domanda, e il punto in cui l'albero risponde |
| Profondità | Il numero massimo di domande prima di una foglia |
| Split | La divisione di un gruppo in due con una domanda |
| Greedy | Che prende la scelta migliore subito, senza guardare avanti |
| Bagging | Addestrare modelli su campioni bootstrap e farne la media |
| Random forest | Tanti alberi profondi e diversi, di cui si fa la media |
| Gradient boosting | Tanti alberi piccoli in sequenza, ognuno corregge i precedenti |
| Learning rate | Quanto della risposta di ogni albero viene usato |
| Early stopping | Fermarsi quando la validation non migliora più |
| Patience | Quanti tentativi senza miglioramenti si aspettano prima di fermarsi |
| Permutation importance | Quanto peggiora il modello se mescoli una colonna |
| Valori SHAP | Quanto ogni colonna ha spostato una singola previsione |
| Dati tabellari | Dati in righe e colonne, come in un foglio di calcolo |

## Esercizio: La domanda migliore, anche con dati mancanti

Le librerie di boosting scelgono le domande un po' diversamente dalla lezione. Per ogni riga usano due numeri: `g`, la derivata della loss (con l'errore quadratico è la previsione meno il valore vero), e `h`, la derivata seconda, che dice quanto quella riga pesa. Così lo stesso codice funziona con qualsiasi loss.

- **`leaf_value`** calcola la risposta di una foglia con la formula nella docstring. `lam` è una penalità come quella di ridge: con pochi esempi la risposta si avvicina a zero.
- **`best_split`** cerca la soglia che dà il guadagno più grande. In più decide da che parte mandare le righe con un valore **mancante** (`NaN`): per ogni soglia prova prima a sinistra, poi a destra. *Suggerimento: metti da parte le righe con `np.isnan`, ordina le altre e usa `cumsum` per le somme progressive.*

È gran parte del motivo per cui questi modelli funzionano così bene su tabelle piene di buchi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 13
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Quattro clienti con età 20, 30, 40, 50 spendono 10, 12, 30, 32 euro. Quale soglia sceglie l'albero e quanto vale la somma delle disomogeneità? *Suggerimento: le soglie da provare sono tre. Controlla con il codice del passo 1.*
2. **Il learning rate.** Nel passo 5 prova `rate` 0,03, 0,1, 0,3 e 1. Quanti alberi servono ogni volta, e quale errore ottieni? *Suggerimento: per 0,03 alza `max_trees`.*
3. **Alberi più diversi.** Fai in modo che `best_split` consideri solo 3 colonne scelte a caso a ogni nodo. La foresta migliora? *Suggerimento: usa `rng.choice(X.shape[1], 3, replace=False)`.*
4. **Superare la tendenza.** Nel passo 7 togli prima la retta con `np.polyfit(mesi, vendite, 1)`, addestra il boosting su ciò che resta e somma le due previsioni. *Suggerimento: `np.polyfit` va calcolata solo sui primi 36 mesi.*

**Hai finito quando** hai preso un dataset in tabella vero, hai confrontato media, regressione e boosting sugli stessi dati di test, e per i tre errori più grandi sai dire quale informazione manca al modello.

## Mettiti alla prova

**1. Come sceglie un albero la domanda da fare?**

- **A.** A caso
- **B.** Prova tutte le soglie di tutte le colonne e tiene quella che lascia i due gruppi più omogenei
- **C.** Parte sempre dalla prima colonna

<details>
<summary>Risposta</summary>

**B.** È una ricerca esaustiva, ma si può fare in fretta ordinando i valori e usando le somme progressive.

</details>

**2. Qual è la differenza principale tra random forest e gradient boosting?**

- **A.** Nella prima gli alberi crescono da soli e poi si fa la media, nel secondo ogni albero corregge gli errori dei precedenti
- **B.** La prima usa solo numeri
- **C.** Il secondo non può andare in overfitting

<details>
<summary>Risposta</summary>

**A.** La media riduce l'instabilità di alberi profondi. La somma di tanti alberi piccoli, uno dopo l'altro, riduce l'errore che resta.

</details>

**3. Dimezzi il learning rate del boosting. Che cosa ti aspetti?**

- **A.** Che servano circa la metà degli alberi
- **B.** Che non cambi niente
- **C.** Che servano circa il doppio degli alberi

<details>
<summary>Risposta</summary>

**C.** Ogni albero corregge la metà di prima, quindi per arrivare allo stesso punto ne servono di più. Lascia decidere il numero all'early stopping.

</details>

**4. Le vendite crescono ogni mese. Il boosting, addestrato fino a dicembre, che cosa prevede per giugno?**

- **A.** Più o meno il livello di dicembre
- **B.** Il valore giusto, perché vede la crescita
- **C.** Zero

<details>
<summary>Risposta</summary>

**A.** Una foglia risponde con la media di valori già visti, quindi il modello non può andare oltre. Conviene prevedere la variazione invece del livello.

</details>

**5. Mescoli a caso i valori di una colonna e l'errore non cambia. Che cosa hai scoperto?**

- **A.** Che la colonna contiene errori
- **B.** Che il modello non la sta usando
- **C.** Che la colonna è la più importante

<details>
<summary>Risposta</summary>

**B.** È la permutation importance: se rovinare una colonna non fa danni, il modello può farne a meno. Attento però alle colonne gemelle, che si coprono a vicenda.

</details>

## Per approfondire

- [XGBoost: Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [MLU-Explain: Decision Trees](https://mlu-explain.github.io/decision-tree/)
- [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)

---

[← 12. Regressione logistica: dalla probabilità alla decisione](../12-logistic-regression/README.it.md) &nbsp;·&nbsp; [14. Clustering e PCA: trovare gruppi senza etichette →](../14-clustering-pca/README.it.md)
