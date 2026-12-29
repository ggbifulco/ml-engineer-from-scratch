[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Regressione lineare: prevedere un numero

Quanto vale una casa? Costruisci da zero il modello più semplice che ci sia, impari a leggere i suoi errori e scopri perché a volte conviene tenerlo a freno.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/11-linear-regression/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/linear-regression)

## A cosa serve

Vuoi vendere casa. L'agenzia ti dice "200.000 euro", ma come ci è arrivata? Probabilmente ha guardato a quanto sono state vendute le case simili, ha aggiunto qualcosa per il piano alto e ha tolto qualcosa per l'età dell'edificio.

La **regressione lineare** fa la stessa cosa, con i numeri al posto dell'intuito. Guarda gli esempi passati e impara quanto vale ogni metro quadro, ogni piano, ogni anno in più. Poi somma.

È il modello più semplice che esista, e proprio per questo è il primo da provare:

- si addestra in un istante;
- lo spieghi a chiunque, perché ogni peso ha un significato;
- ti dà una **baseline**, cioè un risultato di partenza da battere. Se una rete neurale con un milione di parametri fa meglio dell'1%, sai quanto vale davvero tutta quella complessità.

C'è un altro motivo per studiarla bene. Quasi tutti i problemi che incontrerai con i modelli grandi si vedono già qui, in piccolo: l'overfitting, le colonne che si copiano, i pesi che impazziscono. Qui però puoi capirli fino in fondo.

In questa lezione costruisci il modello, impari a misurarlo, poi fai la cosa che distingue chi sa usarlo: **leggere i suoi errori**. Ti servono le lezioni sull'algebra lineare e sulla statistica.

## Come funziona

### Una retta tra i punti

Partiamo da cinque case, di cui conosciamo la superficie e il prezzo. Le parole da ricordare sono due:

- la **feature** è ciò che sai (i metri quadri), e si indica con $x$;
- il **target** è ciò che vuoi prevedere (il prezzo), e si indica con $y$.

Il modello è una retta:

$$
\hat{y} = b + w\,x
$$

$\hat{y}$ si legge "y cappuccio": è la previsione, mentre $y$ senza cappuccio è il valore vero. $w$ è il **peso**, cioè quanto cresce il prezzo per ogni metro quadro in più. $b$ è l'**intercetta**, il punto di partenza quando $x$ vale zero.

![Cinque case, la retta e gli errori](figures/line.it.svg)

*I punti blu sono le case vere. I segmenti rossi sono gli errori: la distanza verticale tra il prezzo e la retta.*

### Quale retta è la migliore?

Per ogni casa c'è un errore, $y - \hat{y}$. Alcuni sono positivi, altri negativi: sommandoli si annullerebbero. Allora si elevano al quadrato e si fa la media. È l'**errore quadratico medio** (*mean squared error*, MSE):

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

Il quadrato ha anche un altro effetto: un errore doppio pesa quattro volte tanto. Il modello preferisce quindi tanti errori piccoli a uno enorme.

Se cambi la pendenza e guardi l'MSE, ottieni una parabola. Ha un solo punto più basso, quindi esiste **una sola retta migliore**, senza minimi locali in cui restare bloccati.

![L'errore al variare della pendenza](figures/bowl.it.svg)

*Troppo piatta o troppo ripida, la retta sbaglia di più. Il minimo sta in un punto solo.*

Nel punto più basso la derivata è zero. Facendo il conto si ottiene una formula diretta, senza gradient descent:

$$
w = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}
\qquad
b = \bar{y} - w\,\bar{x}
$$

$\bar{x}$ e $\bar{y}$ sono le medie. Il numeratore lo hai già visto nella correlazione: misura quanto $x$ e $y$ salgono insieme. Il denominatore lo riporta nell'unità giusta, cioè migliaia di euro per metro quadro.

### Più colonne insieme

Una casa non è fatta solo di metri quadri. Con tre feature il modello diventa:

$$
\hat{y} = b + w_1 \cdot \text{superficie} + w_2 \cdot \text{età} + w_3 \cdot \text{piano}
$$

È un prodotto scalare più un numero. Se metti tutte le case in una matrice $X$, una riga per casa, e aggiungi una colonna di 1 per l'intercetta, tutte le previsioni si scrivono in un colpo: $\hat{y} = Xw$.

Anche qui esiste una formula per il minimo, le **equazioni normali**:

$$
X^\top X\, w = X^\top y
$$

È un sistema di equazioni, come quelli che hai risolto nella lezione sull'algebra lineare. C'è anche un'immagine che aiuta: $\hat{y}$ è la **proiezione** di $y$ sullo spazio delle colonne, cioè il punto più vicino a $y$ che si può raggiungere combinandole. NumPy fa il conto con `np.linalg.lstsq` (*least squares*, minimi quadrati).

### È andata bene? Dipende rispetto a che cosa

Misurare il modello sugli stessi dati con cui ha imparato è come interrogare uno studente sugli esercizi già corretti. Per questo si mettono da parte alcune case che non vede mai durante l'apprendimento:

- il **training set** serve per imparare;
- il **test set** serve per il controllo finale.

Sul test set si calcola di solito la radice dell'MSE, chiamata **RMSE**, perché torna in euro invece che in euro al quadrato. Poi serve un confronto. La baseline più semplice risponde sempre con il prezzo medio. Da qui nasce $R^2$ (si legge "erre quadro"):

$$
R^2 = 1 - \frac{\text{MSE del modello}}{\text{MSE di chi risponde la media}}
$$

Vale 1 se il modello è perfetto e 0 se non è meglio della media. Può anche essere negativo: vuol dire che fa peggio della media, e succede più spesso di quanto si creda.

### I residui: l'errore ha qualcosa da dirti

Un **residuo** è l'errore su una singola casa. Dopo il primo modello non guardare solo la media: mettili in un grafico, prima contro una feature e poi contro un'altra.

![I residui disegnano una U](figures/residuals.it.svg)

*Ogni punto è una casa, l'arancione è la media per fascia d'età. Le case nuove e quelle d'epoca valgono più del previsto.*

Se il modello avesse colto tutto, i punti sarebbero sparsi intorno allo zero senza nessun disegno. Qui invece c'è una U: le case molto nuove e quelle molto vecchie valgono più di quanto dica il modello, quelle di mezza età di meno. Una retta non può piegarsi, quindi da sola non ci arriverà mai.

La soluzione è sorprendente: aggiungi una colonna con **l'età al quadrato**. Il modello resta una somma pesata, quindi è ancora lineare *nei pesi*, ma la curva che disegna può essere una parabola. È il primo esempio di **feature engineering**, a cui dedicheremo un'intera lezione.

| Forma dei residui | Che cosa vuol dire | Che cosa provare |
|---|---|---|
| Nuvola senza forma | Il modello ha colto ciò che poteva | Fermati, o cerca dati nuovi |
| Una curva | La relazione non è dritta | Il quadrato o il logaritmo di una feature |
| Un ventaglio che si apre | L'errore cresce con il valore | Prevedi il logaritmo del target |
| Un punto lontanissimo | Un outlier | Controlla quel dato, uno per uno |

### Colonne gemelle

Mettiamo che nella tabella ci siano sia i metri quadri sia i piedi quadri. Dicono la stessa cosa. Quanto merito va a ciascuna? Metà e metà, tutto alla prima, oppure 500 alla prima e −433 alla seconda: la previsione non cambia quasi, quindi i dati non sanno scegliere. Questo problema si chiama **collinearità**.

![I pesi di due colonne gemelle](figures/twins.it.svg)

*Tre gruppi diversi di 40 case. Senza penalità i pesi cambiano ogni volta, anche di segno. Con ridge restano fermi.*

### Tenere a freno i pesi

Il rimedio è aggiungere alla loss una **penalità** per i pesi grandi. Si chiama **regolarizzazione**, e ne esistono due versioni:

$$
\text{ridge: } \text{MSE} + \lambda \sum_j w_j^2
\qquad\qquad
\text{lasso: } \text{MSE} + \lambda \sum_j |w_j|
$$

$\lambda$ si legge "lambda" ed è un numero che scegli tu: più è grande, più il modello viene frenato. Con 0 torni al modello di partenza. L'intercetta non si penalizza, perché dipende solo dal livello generale dei prezzi.

![Come ridge e lasso cambiano un peso](figures/shrink.it.svg)

*In orizzontale il peso che uscirebbe senza penalità, in verticale quello che resta.*

- **Ridge** divide tutti i pesi per un fattore: diventano più piccoli, mai zero.
- **Lasso** sottrae una quantità fissa: quelli piccoli arrivano a zero e ci restano. In pratica sceglie da solo le feature.

Tutti e due confrontano i pesi tra loro, quindi le colonne devono avere la **stessa scala**. Se misuri la superficie in centimetri quadri, il suo peso diventa minuscolo e la penalità non lo tocca. Per questo prima si standardizza, come hai visto nella lezione sulla statistica.

### Quando il modello impara a memoria

La regolarizzazione serve anche per un secondo problema. Se aggiungi superficie², superficie³ e così via fino alla nona potenza, la curva può piegarsi quanto vuole.

![Una retta e una curva di grado 9](figures/degree.it.svg)

*La curva rossa sbaglia meno sui 15 punti noti, ma tra un punto e l'altro fa cose senza senso.*

Con 15 case e 9 potenze il modello insegue anche il rumore: il prezzo un po' più alto di una casa, quello un po' più basso di un'altra. Sui dati noti migliora, su quelli nuovi crolla. È l'**overfitting**. Il problema opposto, un modello troppo rigido per cogliere la forma vera, è l'**underfitting**: è quello che succedeva con l'età prima di aggiungere il quadrato.

## Scriviamo il codice

### Passo 1: la retta, con la formula

`dx` e `dy` sono le distanze dalla media. Il resto è la formula vista sopra, scritta in NumPy.

```python
import numpy as np

size = np.array([40, 60, 70, 90, 120])                     # square metres
price = np.array([130, 135, 200, 200, 285])                # thousands of euros

dx, dy = size - size.mean(), price - price.mean()
slope = (dx * dy).sum() / (dx ** 2).sum()
intercept = price.mean() - slope * size.mean()
print(f"price = {intercept:.1f} + {slope:.2f} * size")
print("predictions", (intercept + slope * size).round(0))
print("errors     ", (price - intercept - slope * size).round(0))
print(f"a flat of 80 square metres: {intercept + slope * 80:.0f} thousand euros")
```
```text
price = 40.9 + 1.96 * size
predictions [119. 159. 178. 217. 276.]
errors      [ 11. -24.  22. -17.   9.]
a flat of 80 square metres: 198 thousand euros
```

Ogni metro quadro in più vale 1.960 euro. L'intercetta, 40,9, sarebbe il prezzo di una casa di zero metri quadri: non ha un senso reale, serve solo a mettere la retta alla giusta altezza.

### Passo 2: provare altre rette

Se la formula è giusta, qualunque altra retta deve avere un errore più grande.

```python
def mse(a, b):
    return ((price - a - b * size) ** 2).mean()            # a: intercept, b: slope

for a, b in [(100, 1.0), (30, 2.0), (30, 2.5), (intercept, slope)]:
    print(f"intercept {a:5.1f}, slope {b:.2f}: mean squared error {mse(a, b):7.1f}")
```
```text
intercept 100.0, slope 1.00: mean squared error  1190.0
intercept  30.0, slope 2.00: mean squared error   370.0
intercept  30.0, slope 2.50: mean squared error  1420.0
intercept  40.9, slope 1.96: mean squared error   304.9
```

### Passo 3: trecento case e tre feature

Creiamo dati finti, così conosciamo la verità: il prezzo dipende dalla superficie, dal piano e dall'età in modo curvo. Il modello non lo sa.

`np.c_[...]` affianca le colonne. `w[1:]` prende tutti i pesi tranne il primo, che è l'intercetta.

```python
rng = np.random.default_rng(3)
n = 300
area = rng.uniform(35, 160, n)
age = rng.uniform(0, 80, n)                                # years since it was built
floor = rng.integers(0, 7, n)
value = 40 + 2.1 * area + 3 * floor + 0.045 * (age - 40) ** 2 + rng.normal(0, 12, n)

train, test = np.arange(n) < 200, np.arange(n) >= 200      # 200 flats to learn, 100 to check
rmse = lambda errors: np.sqrt((errors ** 2).mean())

def fit(X, y):
    Z = np.c_[np.ones(len(X)), X]                          # a column of ones gives the intercept
    return np.linalg.lstsq(Z, y, rcond=None)[0]

def predict(w, X): return w[0] + X @ w[1:]

X = np.c_[area, age, floor]
w = fit(X[train], value[train])
print("intercept, area, age, floor:", w.round(2))
print(f"always the mean: error {rmse(value[test] - value[train].mean()):.1f}")
err = rmse(value[test] - predict(w, X[test]))
r2 = 1 - err ** 2 / rmse(value[test] - value[train].mean()) ** 2
print(f"linear model:    error {err:.1f}, R2 {r2:.3f}")
```
```text
intercept, area, age, floor: [70.08  2.08 -0.15  3.3 ]
always the mean: error 80.2
linear model:    error 24.5, R2 0.906
```

Il modello sbaglia di 24.500 euro, contro gli 80.200 di chi risponde sempre la media. $R^2$ è 0,906: sembra ottimo. Molti si fermerebbero qui.

Guarda però il peso dell'età: −0,15, cioè 150 euro in meno all'anno. Secondo il modello l'età non conta quasi niente.

### Passo 4: chiedere agli errori

Dividiamo le case in fasce d'età e calcoliamo l'errore medio di ciascuna. Un modello che ha colto l'effetto dell'età darebbe circa zero ovunque.

```python
residuals = value[train] - predict(w, X[train])
for low in (0, 16, 32, 48, 64):
    group = (age[train] >= low) & (age[train] < low + 16)
    print(f"age {low:2d}-{low + 16}: average error {residuals[group].mean():+6.1f}")

X2 = np.c_[area, age, floor, age ** 2]                     # one more column: the age squared
w2 = fit(X2[train], value[train])
print(f"with age squared: error {rmse(value[test] - predict(w2, X2[test])):.1f}")
```
```text
age  0-16: average error  +22.5
age 16-32: average error  -15.8
age 32-48: average error  -22.1
age 48-64: average error  -13.1
age 64-80: average error  +31.2
with age squared: error 12.5
```

Le case nuove valgono 22.500 euro più del previsto, quelle di mezza età 22.100 di meno. L'età conta moltissimo, ma la discesa e la risalita si annullavano a vicenda.

Con una sola colonna in più l'errore si dimezza, da 24,5 a 12,5. È quasi il minimo possibile, perché nei dati c'è un rumore di 12. Non abbiamo cambiato modello: abbiamo **ascoltato gli errori**.

### Passo 5: due colonne gemelle

`ridge` standardizza le colonne, poi risolve le equazioni normali con un'aggiunta: `strength * np.eye(...)` somma λ sulla diagonale. `np.eye` è la matrice identità.

```python
def ridge(X, y, strength):
    mean, sd = X.mean(0), X.std(0)
    Z = (X - mean) / sd                                    # same scale for all columns
    A = Z.T @ Z + strength * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return w, lambda new: y.mean() + (new - mean) / sd @ w

feet = area * 10.76 + rng.normal(0, 3, n)                  # the same area, in square feet
twins = np.c_[area, feet]
for strength in (0, 5):
    print(f"strength {strength}")
    for k in range(3):                                     # three different groups of 40 flats
        rows = np.arange(40) + 40 * k
        w_, _ = ridge(twins[rows], value[rows], strength)
        print(f"   group {k + 1}: weights {w_.round(0)}")
```
```text
strength 0
   group 1: weights [-369.  440.]
   group 2: weights [152. -82.]
   group 3: weights [ 260. -197.]
strength 5
   group 1: weights [33. 34.]
   group 2: weights [33. 33.]
   group 3: weights [30. 29.]
```

Senza penalità, tre gruppi di case dello stesso mercato danno pesi del tutto diversi. Se nel primo gruppo leggessi −369, concluderesti che una casa più grande vale meno. Con ridge i pesi sono circa 33 e 33, stabili e sensati.

Nota che la somma dei due sta sempre tra 60 e 71: la previsione era buona anche prima. Erano le *spiegazioni* a non esserlo.

### Passo 6: imparare a memoria

Ora la verità è una retta, ma diamo al modello la possibilità di usare fino a nove potenze. Impara da 15 case e lo controlliamo su 100 nuove.

```python
few = np.arange(15)                                        # only 15 flats to learn from
centred = (area - 97) / 63                                 # between -1 and 1
powers = lambda d: np.stack([centred ** k for k in range(1, d + 1)], axis=1)
simple = 40 + 2.1 * area + rng.normal(0, 20, n)            # the truth is a straight line

for degree, strength in [(1, 0), (3, 0), (9, 0), (9, 1)]:
    P = powers(degree)
    _, f = ridge(P[few], simple[few], strength)
    known, new = rmse(simple[few] - f(P[few])), rmse(simple[test] - f(P[test]))
    print(f"degree {degree}, strength {strength}: "
          f"error on the 15 flats {known:4.1f}, on new ones {new:7.1f}")
```
```text
degree 1, strength 0: error on the 15 flats 11.8, on new ones    22.5
degree 3, strength 0: error on the 15 flats 11.6, on new ones    25.8
degree 9, strength 0: error on the 15 flats  7.4, on new ones 24132.1
degree 9, strength 1: error on the 15 flats 12.5, on new ones    28.1
```

Leggi la terza riga. L'errore sulle case note è il più basso, 7,4. Su quelle nuove è 24.132, cioè 24 milioni di euro. Se avessi guardato solo la prima colonna, avresti scelto proprio questo modello.

Con una piccola penalità, le stesse nove potenze tornano a un errore di 28. Il modello *può* piegarsi, ma piegarsi costa, quindi lo fa solo se serve.

### Passo 7: lasso fa pulizia

Aggiungiamo otto colonne di numeri a caso. `lasso` aggiorna un peso alla volta: calcola quanto quella colonna spiega degli errori rimasti (`c`), poi sottrae `strength`. Se il risultato scende sotto zero, il peso diventa zero.

```python
def lasso(X, y, strength, rounds=200):
    Z, r = (X - X.mean(0)) / X.std(0), y - y.mean()
    w = np.zeros(Z.shape[1])
    for _ in range(rounds):
        for j in range(len(w)):                            # one weight at a time
            r += Z[:, j] * w[j]                            # errors without column j
            c = (Z[:, j] * r).mean()
            w[j] = np.sign(c) * max(abs(c) - strength, 0)  # small ones become exactly 0
            r -= Z[:, j] * w[j]
    return w

useless = rng.normal(size=(n, 8))                          # 8 columns of pure noise
many = np.c_[X2[:, :3], useless]
print("ridge", ridge(many[train], value[train], 5)[0].round(1))
print("lasso", lasso(many[train], value[train], 3).round(1))
```
```text
ridge [68.  -3.3  6.3  0.4 -0.2  0.8 -0.4  1.1  0.2 -1.3 -0.8]
lasso [66.5 -0.1  3.5  0.   0.   0.  -0.   0.   0.  -0.  -0. ]
```

Ridge tiene tutte e undici le colonne, con pesi piccoli sul rumore. Lasso azzera le otto inutili e tiene superficie e piano.

Attenzione però al secondo numero: lasso ha quasi cancellato l'**età**, che invece conta molto. Qui gli abbiamo dato l'età senza il quadrato, e in quella forma sembra inutile. Lasso sceglie tra le colonne che gli dai: non sa inventare quella giusta.

Per eseguirlo: `python learn.py run 11`.

## In produzione

### Con scikit-learn

Nel lavoro userai **scikit-learn**, la libreria più diffusa per il machine learning classico. `make_pipeline` incolla la standardizzazione al modello, così i dati nuovi passano per gli stessi passaggi. `RidgeCV` prova da solo diverse penalità e tiene la migliore.

```python
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
model.fit(X_train, y_train)
print("R2 on the test set:", model.score(X_test, y_test))
print("chosen penalty:", model[-1].alpha_)
```

Quello che qui abbiamo chiamato λ, in scikit-learn si chiama `alpha`.

### Prezzi, stipendi, vendite: prova il logaritmo

Molte grandezze crescono in proporzione: una casa in centro costa il 30% in più, non 30.000 euro in più. In questi casi prevedi il **logaritmo** del prezzo e alla fine torna indietro con l'esponenziale. I pesi si leggono allora come percentuali: 0,05 vuol dire circa il 5% in più per ogni unità.

$$
\ln \hat{y} = b + w\,x \quad\Longrightarrow\quad \hat{y} = e^{b} \cdot e^{w x}
$$

Un avviso: tornando indietro ottieni un valore vicino alla *mediana*, non alla media. Se devi sommare tante previsioni, per esempio per un budget, il totale verrà un po' basso.

### Dire anche quanto sei incerto

"Vale 198.000 euro" è meno utile di "vale tra 175.000 e 220.000". La strada più semplice è guardare i residui su dati mai visti: se nel 90% dei casi stanno tra −23 e +22, aggiungi quei due numeri alla previsione. Un'alternativa è la **quantile regression** (`QuantileRegressor`), che impara direttamente frasi come "nel 90% dei casi costerà meno di…".

### Che cosa scrivere nel report

1. L'errore del modello, in un'unità che chi legge capisce: euro, minuti, pezzi.
2. L'errore di almeno una baseline banale: la media, oppure l'ultimo valore noto se lavori con il tempo.
3. Il grafico dei residui contro le due o tre feature più importanti.
4. L'intervallo in cui il modello vale: "case tra 35 e 160 metri quadri".

## Errori tipici

**Scambi un peso per una causa.** Le case con il camino costano di più, ma costruirne uno non aggiunge 20.000 euro: i camini stanno spesso in case già belle. Il peso dice che cosa va insieme al prezzo, non che cosa lo fa salire.

**Prevedi fuori dall'intervallo che hai visto.** Hai imparato da case fino a 160 metri quadri e chiedi il prezzo di una villa di 600. La retta risponde senza esitare, ma sta tirando a indovinare.

**Un solo dato sbagliato sposta tutto.** Una casa registrata a 2 milioni invece di 200.000 euro ha un errore enorme, e il quadrato lo rende gigantesco. Cerca gli outlier, oppure usa la **Huber loss**, che da una certa distanza in poi smette di elevare al quadrato.

**Usi ridge o lasso senza standardizzare.** La penalità colpisce le colonne in base alla loro unità di misura, non alla loro importanza.

**Ti fidi solo di $R^2$.** Al passo 3 era 0,906 e il modello stava ignorando l'età. Un numero alto non sostituisce il grafico dei residui.

**Scegli la penalità guardando il test set.** Allora non è più un test: l'hai usato per decidere. Per scegliere serve un terzo gruppo di dati, il validation set, di cui parleremo nel prossimo modulo.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Feature | Un'informazione che il modello usa per prevedere |
| Target | Il valore che vuoi prevedere |
| Peso (o coefficiente) | Quanto cambia la previsione se la feature aumenta di 1 |
| Intercetta | Il punto di partenza, quando tutte le feature valgono zero |
| MSE | La media degli errori al quadrato |
| RMSE | La radice dell'MSE, nella stessa unità del target |
| R² | Quanto il modello migliora rispetto a rispondere sempre la media |
| Baseline | Un risultato semplice da battere |
| Training set e test set | I dati per imparare e quelli per il controllo finale |
| Residuo | Valore vero meno previsione, per un singolo esempio |
| Collinearità | Due o più colonne che dicono quasi la stessa cosa |
| Regolarizzazione | Una penalità che scoraggia i pesi grandi |
| Ridge | Penalità sui quadrati: rimpicciolisce tutti i pesi |
| Lasso | Penalità sui valori assoluti: porta a zero i pesi inutili |
| Overfitting | Il modello impara anche il rumore e sbaglia sui dati nuovi |
| Underfitting | Il modello è troppo rigido per cogliere la forma dei dati |

## Esercizio: Scegliere la penalità giusta

Quanto deve essere forte la penalità di ridge? Per saperlo conviene escludere una casa alla volta, prevederla con il modello addestrato sulle altre e misurare l'errore. Si chiama **leave-one-out**.

- **`fit`** calcola i pesi con le equazioni normali più la penalità. La prima colonna è fatta di 1 e la sua penalità è zero. *Suggerimento: `np.linalg.solve(Z.T @ Z + P, Z.T @ y)`, dove `P` è una matrice con le penalità sulla diagonale.*
- **`loo_errors`** calcola gli errori di tutte le case escluse, senza addestrare `n` modelli. Basta un solo modello: l'errore sulla casa esclusa è il suo residuo diviso per `1 - h`, dove `h` dice quanto quella casa attira la retta verso di sé. *Suggerimento: gli `h` sono la diagonale della matrice `H` descritta nella docstring.*
- **`choose_ridge`** prova le penalità proposte e restituisce quella con l'errore quadratico medio più basso.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 11
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Prendi tre punti: (1, 2), (2, 3), (3, 7). Calcola pendenza e intercetta con carta e penna, poi controlla con il passo 1. *Suggerimento: le medie sono 2 e 4.*
2. **Un dato sbagliato.** Nel passo 1 cambia l'ultimo prezzo da 285 a 2.850. Quanto vale adesso il metro quadro? Che cosa concludi sugli outlier? *Suggerimento: guarda anche gli errori delle altre quattro case.*
3. **Quanta penalità?** Nel passo 6 prova, per il grado 9, le penalità 0,001, 0,1, 1, 10 e 1.000. Disegna l'errore sulle case nuove. *Suggerimento: ha la forma di una U, con l'overfitting da una parte e l'underfitting dall'altra.*
4. **Dati veri.** Carica `fetch_california_housing` da `sklearn.datasets`, costruisci una baseline e un modello lineare, poi guarda i residui contro ogni colonna. *Suggerimento: la latitudine e la longitudine, prese da sole, non hanno un effetto dritto.*

**Hai finito quando** hai migliorato il primo modello di almeno il 10% e ogni colonna che hai aggiunto nasce da un grafico dei residui che sai mostrare.

## Mettiti alla prova

**1. Il tuo modello sbaglia in media di 24.000 euro. È un buon risultato?**

- **A.** Sì, è un errore piccolo
- **B.** Non si può dire senza un confronto, per esempio con chi risponde sempre la media
- **C.** No, un modello deve sbagliare meno di 1.000 euro

<details>
<summary>Risposta</summary>

**B.** Un errore ha senso solo accanto a una baseline. Qui rispondere sempre la media sbagliava di 80.000 euro, quindi 24.000 è un bel passo avanti.

</details>

**2. Metti gli errori in un grafico e vedi che disegnano una U. Che cosa ti dicono?**

- **A.** Che al modello manca qualcosa, per esempio una colonna al quadrato
- **B.** Che il modello è perfetto
- **C.** Che i dati sono sbagliati

<details>
<summary>Risposta</summary>

**A.** Se il modello avesse colto tutto, gli errori sarebbero sparsi senza forma. Una forma riconoscibile è informazione che non ha ancora usato.

</details>

**3. Due colonne dicono quasi la stessa cosa e i loro pesi sono −369 e +440. Che cosa provi?**

- **A.** Aumenti i decimali
- **B.** Dividi il prezzo per mille
- **C.** Togli una delle due colonne, oppure usi ridge

<details>
<summary>Risposta</summary>

**C.** I dati non permettono di dividere il merito tra due gemelle. Ridge sceglie la soluzione con i pesi più piccoli, cioè circa metà ciascuna.

</details>

**4. Una curva di grado 9 passa vicinissima ai 15 punti noti, ma sbaglia di molto sulle case nuove. Come si chiama questo problema?**

- **A.** Underfitting
- **B.** Overfitting
- **C.** Standardizzazione

<details>
<summary>Risposta</summary>

**B.** Ha imparato anche il rumore di quei 15 punti. Per accorgersene servono dati che il modello non ha mai visto.

</details>

**5. Che cosa sa fare lasso che ridge non fa?**

- **A.** Portare alcuni pesi esattamente a zero
- **B.** Funzionare senza dati
- **C.** Prevedere categorie

<details>
<summary>Risposta</summary>

**A.** Lasso sottrae a ogni peso una quantità fissa, quindi quelli piccoli spariscono. Ridge li rimpicciolisce tutti in proporzione, ma non li azzera.

</details>

## Per approfondire

- [An Introduction to Statistical Learning (free book)](https://www.statlearning.com/)
- [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html)
- [MLU-Explain: Linear Regression](https://mlu-explain.github.io/linear-regression/)

---

[← 10. I modi di imparare: la mappa del machine learning](../10-learning-types/README.it.md) &nbsp;·&nbsp; [12. Regressione logistica: dalla probabilità alla decisione →](../12-logistic-regression/README.it.md)
