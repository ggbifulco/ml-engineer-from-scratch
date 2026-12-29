[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Anomaly detection: trovare quello che non dovrebbe esserci

Una pompa si rompe due volte l'anno, quindi di guasti da mostrare a un modello quasi non ce ne sono. Impari a riconoscere lo strano conoscendo bene il normale: soglie robuste, Mahalanobis, isolation forest, LOF e autoencoder, tutti alla prova sugli stessi quattro guasti.

[English](README.md) · Italiano &nbsp;|&nbsp; 160 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/20-anomaly-detection/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/anomaly-detection)

## A cosa serve

In una fabbrica di bibite c'è una pompa. Se si ferma, si ferma tutto, e ogni ora costa migliaia di euro. Hai due anni di misure, una all'ora: vibrazioni, velocità, potenza, temperatura. Ti chiedono: "Puoi avvisarci **prima** che si rompa?"

Viene spontaneo addestrare un classificatore, "sta per rompersi" o "tutto bene". Ma in due anni la pompa si è rotta quattro volte. Quattro esempi, e tutti diversi: un tubo ostruito, una perdita, aria nel circuito, un regolatore bloccato. Il quinto guasto sarà ancora diverso, e nessun classificatore può riconoscere qualcosa che non gli è mai stato mostrato.

Allora si rovescia la domanda. Di guasti ne hai quattro, ma di ore **normali** ne hai diciassettemila. Impari benissimo come si comporta la pompa quando sta bene, e segnali tutto quello che non le somiglia. Si chiama **anomaly detection**.

È lo stesso problema di molti altri mestieri: carte di credito clonate, accessi sospetti a una rete, pezzi difettosi, sensori rotti, errori di battitura in una contabilità. In questa lezione:

- costruisci diversi rilevatori, dal più semplice al più elaborato, e li provi sugli stessi quattro guasti;
- cerchi anomalie in una serie temporale, dove conta anche **quando** succede qualcosa;
- affronti la parte più difficile, che non è il modello: quanti allarmi può sopportare chi li riceve.

Ti servono la statistica, la PCA, gli alberi decisionali e la lezione sulle metriche.

## Come funziona

### Tre tipi di anomalia

"Strano" vuol dire almeno tre cose diverse, e ognuna si cerca in modo diverso.

![Tre tipi di anomalia](figures/kinds.it.svg)

*In rosso il punto, o il tratto, fuori posto.*

- **Singola**: un valore assurdo in sé. La temperatura segna 400 gradi.
- **Contestuale**: un valore normale, nel momento sbagliato. 50 gradi vanno bene a metà mattina, non alle tre di notte.
- **Collettiva**: ogni valore preso da solo va bene, è l'insieme a essere impossibile. Il sensore ripete lo stesso numero per dodici ore.

### Il guasto che si nasconde da solo

Il metodo più ovvio è lo **z-score** della lezione di statistica: quante deviazioni standard dista un valore dalla media? Oltre 3, allarme. Ma guarda dieci pompe, due delle quali vibrano quattro volte più delle altre:

![Sono i guasti stessi ad allargare la fascia normale, e ci si nascondono dentro](figures/masking.it.svg)

*In rosso le pompe rotte, in blu quelle sane.*

I due valori rotti hanno alzato la media da 2,15 a 3,65 e la deviazione da 0,15 a 3. Con questi numeri il valore peggiore, 9,8, dista solo $(9{,}8 - 3{,}65) / 3 = 2$ deviazioni: nessun allarme. Si chiama **masking**, mascheramento.

La cura è usare misure che non si lasciano spostare da pochi valori estremi. Al posto della media, la **mediana**: il valore che sta a metà quando li metti in fila. Al posto della deviazione, la **MAD** (*median absolute deviation*): la mediana delle distanze dalla mediana.

$$
z_{\text{robusto}} = 0{,}6745 \cdot \frac{x - \text{mediana}}{\text{MAD}}
$$

Il numero 0,6745 serve solo a rendere la scala confrontabile con quella dello z-score, quando i dati hanno la forma a campana. Nell'esempio la mediana è 2,2 e la MAD 0,15, quindi 9,8 ottiene $0{,}6745 \cdot 7{,}6 / 0{,}15 = 34$. Impossibile non vederlo.

### Quando è strana la combinazione

La potenza che assorbe una pompa cresce con il **cubo** della velocità: se gira il doppio, consuma otto volte tanto. La nostra lavora in due regimi, lento di notte e veloce di giorno. Ecco le ore normali e quattro guasti:

![Ore normali, quattro guasti e il confine tracciato da Mahalanobis](figures/pump.it.svg)

*Ogni punto blu è un'ora di lavoro. Presi una colonna alla volta, i quattro guasti hanno valori normali.*

- **ostruita**: consuma troppo per la velocità a cui gira;
- **perdita**: lo stesso, ma nel regime lento;
- **aria dentro**: consuma troppo poco;
- **a metà velocità**: la potenza è giusta, ma da quel punto la pompa dovrebbe passare in pochi secondi, non restarci un'ora.

Nessuno di questi valori è insolito preso da solo. La **distanza di Mahalanobis** è uno z-score che tiene conto dei legami tra le colonne:

$$
d(x) = \sqrt{(x - \mu)^\top\, \Sigma^{-1}\, (x - \mu)}
$$

- $\mu$ è il vettore delle medie;
- $\Sigma$ è la **matrice di covarianza**: sulla diagonale ci sono le varianze, fuori dalla diagonale quanto due colonne si muovono insieme;
- $\Sigma^{-1}$ è la sua inversa, che fa la parte di "dividere per la deviazione".

Il risultato è un confine a forma di ellisse, allungato nella direzione in cui i dati si muovono di solito. È un gran passo avanti, con un limite evidente nel disegno: un'ellisse sola non può descrivere due gruppi, e l'ora passata a metà velocità ci cade dentro.

### Isolare invece di descrivere

L'**isolation forest** ribalta il ragionamento. Non descrive il normale: prova a **isolare** ogni punto con tagli a caso. Scegli una colonna a caso, un valore a caso, dividi, e continua dalla parte in cui si trova il punto.

![Tagli a caso: il punto strano resta solo in pochissime mosse](figures/cuts.it.svg)

*Ogni linea è un taglio scelto a caso.*

Chi sta in mezzo alla folla ha bisogno di molti tagli, chi sta in disparte resta solo subito. Un albero solo dipende dal caso, quindi se ne fanno centinaia e si calcola la media:

$$
\text{punteggio}(x) = 2^{-\frac{\text{tagli medi per isolare } x}{c(n)}}
$$

$c(n)$ è il numero di tagli che ci si aspetta per un punto qualunque tra $n$. Con $n = 256$ vale circa 10,2. Un punto isolato in 10,2 tagli ottiene $2^{-1} = 0{,}5$, cioè "normale". Uno isolato in 2 tagli ottiene $0{,}87$, molto vicino a 1.

Piace perché è velocissima, non vuole la standardizzazione e regge centinaia di colonne. Ma ogni taglio guarda **una colonna sola**, e tra poco vedrai che cosa comporta.

### Quanto è vuoto intorno a me

Il **LOF** (*local outlier factor*) confronta la densità. Per ogni punto misura quanto sono vicini i suoi vicini, poi chiede la stessa cosa a loro:

$$
\text{LOF}(x) = \frac{\text{densità media attorno ai vicini di } x}{\text{densità attorno a } x}
$$

Se vale circa 1, il punto vive in una zona affollata quanto quella dei suoi vicini. Se vale 3, attorno a loro c'è il triplo della folla che c'è attorno a lui. La parola importante è *local*: abitare a 1 km dal vicino di casa è normale in campagna e stranissimo in centro.

### Comprimere e ricostruire

Nella lezione sulla PCA hai usato l'**errore di ricostruzione**: riduci i dati a pochi numeri, torni indietro e guardi chi viene ricostruito male. La PCA però conosce solo relazioni dritte.

Un **autoencoder** fa la stessa cosa con una rete neurale, come quella piccola che hai costruito nella lezione sulla backpropagation. Riceve la riga, la fa passare da una strettoia, per esempio un numero solo, e deve restituirla uguale:

$$
\text{errore}(x) = \lVert x - \text{ricostruzione}(x) \rVert^2
$$

La strettoia lo costringe a scoprire la regola che lega le colonne, qui "la potenza dipende dalla velocità". Le curve non sono un problema. Chi non rispetta la regola viene ricostruito male. È self-supervised learning: la risposta giusta è l'ingresso stesso.

### Contare prima di festeggiare

Supponiamo che i guasti siano uno ogni mille ore, e che il rilevatore ne trovi 9 su 10, con falsi allarmi solo nell'1% delle ore normali. Sembra ottimo. Su 100.000 ore:

- guasti veri: 100, trovati 90;
- ore normali: 99.900, falsi allarmi 999.

Su 1.089 allarmi, 90 sono veri: **uno su dodici**. È il teorema di Bayes, la stessa trappola del test medico nella lezione sulla probabilità. Quando l'evento è raro, comanda la frequenza di base.

## Scriviamo il codice

### Passo 1: due soglie a confronto

Dieci pompe uguali, dieci misure di vibrazione. Le ultime due sono rotte.

```python
import numpy as np
rng = np.random.default_rng(0)

vibration = np.array([2.1, 2.3, 1.9, 2.2, 2.0, 2.4, 2.1, 2.2, 9.5, 9.8])   # mm/s, last two: broken
def z_score(x): return (x - x.mean()) / x.std()
def robust_z(x):                                           # median and MAD instead of mean and std
    middle = np.median(x)
    return 0.6745 * (x - middle) / np.median(np.abs(x - middle))

print("mean", vibration.mean().round(2), " standard deviation", vibration.std().round(2))
print("z-score  ", z_score(vibration).round(1))
print("robust z ", robust_z(vibration).round(1))
```
```text
mean 3.65  standard deviation 3.0
z-score   [-0.5 -0.4 -0.6 -0.5 -0.5 -0.4 -0.5 -0.5  1.9  2. ]
robust z  [-0.4  0.4 -1.3  0.  -0.9  0.9 -0.4  0.  32.8 34.2]
```

Lo z-score delle pompe rotte è 2, sotto la soglia di 3. Quello robusto è 34. Le pompe sane, in tutti e due i casi, non fanno scattare niente.

### Passo 2: velocità e potenza insieme

`pump` genera le ore di lavoro normale. Per confrontare metodi con scale diverse serve un metro comune: `report` divide ogni punteggio per il valore superato da un'ora normale su cento. Sopra 1 scatta l'allarme, segnato con un asterisco. Le ore usate per fissare il limite (`check`) sono diverse da quelle usate per imparare (`X`).

```python
def pump(hours):
    """Speed (thousand rpm) and power (kW), which grows with the cube. Slow at night."""
    day = rng.random(hours) < 0.7
    speed = np.where(day, rng.normal(2.8, 0.12, hours), rng.normal(1.4, 0.12, hours))
    return np.c_[speed, 0.5 * speed ** 3 + rng.normal(0, 0.35, hours)]

X, check = pump(2000), pump(1000)                          # normal hours: to learn, to set limits
faults = np.array([[2.8, 14.5], [1.5, 5.0], [2.9, 9.0], [2.1, 4.6]])
names = ["blocked", "leak", "air inside", "between speeds"]

def report(method, score):                                 # 1.0 = the limit passed by 1 hour in 100
    limit = np.quantile(score(check), 0.99)
    print(f"{method:22s}", *[f"{n} {v / limit:.1f}" + ("* " if v > limit else "  ")
                             for n, v in zip(names, score(faults))])

mean, std, C_inv = X.mean(0), X.std(0), np.linalg.inv(np.cov(X.T))
def one_at_a_time(A): return np.abs((A - mean) / std).max(1)             # the worst column
def mahalanobis(A): return np.sqrt(np.einsum("ij,jk,ik->i", A - mean, C_inv, A - mean))

report("one column at a time", one_at_a_time)
report("Mahalanobis", mahalanobis)
```
```text
one column at a time   blocked 0.7   leak 0.7   air inside 0.4   between speeds 0.4
Mahalanobis            blocked 1.7*  leak 1.6*  air inside 1.4*  between speeds 0.8
```

Una colonna alla volta non trova niente: 0,7 è lontano dal limite. Mahalanobis trova i tre guasti in cui la potenza non corrisponde alla velocità. Gli sfugge quello a metà velocità, come previsto.

### Passo 3: isolation forest

`grow` costruisce un albero di tagli casuali, `path` conta quanti ne servono per isolare un punto. Quando un ramo si ferma prima, perché ha raggiunto la profondità massima, si aggiunge `c(n)`: i tagli che sarebbero serviti in media per i punti rimasti.

Ogni albero vede solo 256 ore. Non è un ripiego per andare più veloci: con pochi punti, le anomalie sono meno coperte dalla folla.

```python
def c(n):                                                  # average path in a tree with n points
    return 2 * (np.log(n - 1) + 0.5772) - 2 * (n - 1) / n if n > 2 else float(n == 2)

def grow(A, depth, limit):
    if depth == limit or len(A) < 2: return len(A)         # a leaf: how many points are left
    j = rng.integers(A.shape[1])                           # a random column...
    cut = rng.uniform(A[:, j].min(), A[:, j].max())        # ...cut at a random place
    left = A[:, j] < cut
    return j, cut, grow(A[left], depth + 1, limit), grow(A[~left], depth + 1, limit)

def path(tree, x, depth=0):                                # how many cuts to be left alone
    if not isinstance(tree, tuple): return depth + c(tree)
    j, cut, left, right = tree
    return path(left if x[j] < cut else right, x, depth + 1)

def isolation_forest(X, trees=200, sample=256):
    limit = int(np.ceil(np.log2(sample)))
    forest = [grow(X[rng.choice(len(X), sample, replace=False)], 0, limit) for _ in range(trees)]
    def score(A):
        paths = np.array([[path(tree, x) for tree in forest] for x in A])
        return 2 ** (-paths.mean(1) / c(sample))
    return score

report("isolation forest", isolation_forest(X))
excess = lambda A: np.c_[A[:, 0], A[:, 1] - 0.5 * A[:, 0] ** 3]          # measured minus expected
smarter = isolation_forest(excess(np.r_[X, faults]))       # and the faults are among the data
report("  on speed and excess", lambda A: smarter(excess(A)))
```
```text
isolation forest       blocked 0.9   leak 0.9   air inside 0.8   between speeds 1.0
  on speed and excess  blocked 1.1*  leak 1.1*  air inside 1.1*  between speeds 0.9
```

Prima riga: **zero guasti trovati**. È uno dei metodi più consigliati che esistano, e qui fallisce. Il motivo l'hai già letto: ogni taglio guarda una colonna sola, mentre i nostri guasti sono strani solo in **combinazione**.

Il rimedio non è un algoritmo più potente, è una colonna migliore. Chi conosce le pompe sa quanta potenza ci si aspetta a ogni velocità, e la colonna "misurata meno attesa" rende l'ostruzione visibile con un taglio solo. Nella seconda prova abbiamo anche lasciato i guasti dentro i dati, com'è normale quando nessuno li ha ripuliti: questo metodo è nato per cercarli lì in mezzo. Risultato: tre su quattro, anche se di poco.

### Passo 4: LOF

`nearest` trova i vicini, `density` è uno diviso la distanza media da loro. Dentro `density` c'è un dettaglio: nessuna distanza può scendere sotto `reach`, il raggio che contiene i 30 vicini del vicino. Evita che due punti quasi coincidenti diano una densità infinita.

```python
def lof(X, k=30):
    """Local outlier factor: how much emptier it is around me than around my neighbours"""
    Z = (X - mean) / std
    def nearest(A, skip):                                  # skip=1: do not count the point itself
        d = np.sqrt(((A[:, None] - Z[None]) ** 2).sum(-1))
        i = np.argsort(d, axis=1)[:, skip:k + skip]
        return i, np.take_along_axis(d, i, axis=1)
    _, d = nearest(Z, 1)
    reach = d[:, -1]                                       # how far each point's k-th neighbour is
    def density(i, d): return 1 / np.maximum(d, reach[i]).mean(1)
    crowd = density(*nearest(Z, 1))
    def score(A):
        i, d = nearest((A - mean) / std, 0)
        return crowd[i].mean(1) / density(i, d)
    return score

report("LOF", lof(X))
```
```text
LOF                    blocked 2.9*  leak 3.2*  air inside 3.4*  between speeds 3.3*
```

Quattro su quattro, e con ampio margine. Il LOF non fa ipotesi sulla forma dei dati: gli basta sapere che in quel punto, di solito, non c'è nessuno. Il prezzo è che ogni ora nuova va confrontata con tutto l'archivio.

### Passo 5: autoencoder

Usiamo `MLPRegressor` di scikit-learn, una rete neurale pronta. La risposta da imparare è l'ingresso stesso. `(16, 1, 16)` sono i neuroni dei tre layer: larghi, poi la strettoia, poi di nuovo larghi. Per confronto c'è una versione senza curve, che equivale alla PCA.

```python
from sklearn.neural_network import MLPRegressor

def rebuild_error(layers, shape):
    Z = lambda A: (A - mean) / std
    net = MLPRegressor(hidden_layer_sizes=layers, activation=shape, solver="lbfgs",
                       max_iter=3000, random_state=0)
    net.fit(Z(X), Z(X))                                    # the answer is the input itself
    return lambda A: ((net.predict(Z(A)) - Z(A)) ** 2).sum(1)

report("straight, like PCA", rebuild_error((1,), "identity"))
report("autoencoder", rebuild_error((16, 1, 16), "tanh"))
```
```text
straight, like PCA     blocked 4.2*  leak 3.5*  air inside 2.9*  between speeds 0.9
autoencoder            blocked 6.9*  leak 20.8*  air inside 6.6*  between speeds 0.1
```

L'autoencoder protesta molto più forte: 6,9 volte il limite per l'ostruzione, 20,8 per la perdita. Ha imparato la curva, quindi nelle ore normali sbaglia pochissimo.

Ma sull'ultimo guasto dà 0,1: "perfettamente normale". Dal suo punto di vista ha ragione. A metà velocità la potenza è quella giusta, e lui conosce **la regola**, non **la frequenza**. Non sa che lì non ci va mai nessuno.

![Chi trova quale guasto](figures/methods.it.svg)

*Guasti che superano la soglia di 1 falso allarme ogni 100 ore.*

Questa tabella riassume la lezione. Qui vince il LOF, su altri dati perderà. Non esiste il metodo migliore: esistono **domande diverse**, e spesso conviene farne due.

### Passo 6: le anomalie nel tempo

Sessanta giorni di temperatura, che sale di giorno e scende di notte. Abbiamo nascosto due problemi: alle 3 del giorno 50 un valore da metà mattina, e nel giorno 55 un sensore bloccato per dodici ore.

L'idea è quella della lezione sulle serie temporali: prima si toglie la parte prevedibile, poi si guarda il **resto**. Qui la previsione è la mediana della stessa ora nei primi 45 giorni.

```python
hours = np.arange(24 * 60)                                 # sixty days, one value an hour
daily = 45 + 12 * np.sin(2 * np.pi * (hours % 24 - 9) / 24)              # degrees: hot by day
temp = daily + rng.normal(0, 1.0, len(hours))
temp[24 * 50 + 3] = 50                                     # at 3 in the morning, as warm as at 10
temp[24 * 55:24 * 55 + 12] = temp[24 * 55]                 # the sensor is stuck for 12 hours

table = temp.reshape(60, 24)
residual = (table - np.median(table[:45], axis=0)).ravel()               # same hour, past days
width = 1.4826 * np.median(np.abs(residual[:24 * 45]))     # the MAD, on the scale of a deviation
moving = np.array([temp[max(0, t - 5):t + 1].std() for t in hours])      # how much, in six hours
unusual = np.flatnonzero(np.abs(residual) > 5 * width)
still = np.flatnonzero((moving < 0.1) & (hours > 5))
print("plain z-score above 3  ", np.flatnonzero(np.abs(z_score(temp)) > 3))
print("far from the usual hour", unusual)
print("sensor too still       ", still)
```
```text
plain z-score above 3   []
far from the usual hour [1203 1328 1329 1330 1331]
sensor too still        [1325 1326 1327 1328 1329 1330 1331]
```

![Il valore abituale di ogni ora, e le due anomalie](figures/series.it.svg)

*La fascia verde è l'intervallo normale per quell'ora del giorno.*

La soglia semplice non trova nulla, perché 50 gradi li vede ogni giorno. Il confronto con la stessa ora degli altri giorni trova subito l'ora 1203, cioè le 3 del giorno 50.

Il sensore bloccato (ore 1320-1331) è più subdolo. Per le prime otto ore il valore fermo è credibile, e il resto se ne accorge solo alla fine. Il controllo sul **movimento**, che cerca sei ore di fila quasi immobili, avvisa già dopo cinque. Aggiungilo sempre: i sensori che si bloccano sono un guasto molto comune, e una soglia sul valore non li vede.

### Passo 7: quanti allarmi?

Lasciamo stare le pompe e simuliamo un rilevatore qualunque, piuttosto bravo. Le ore sono 100.000, i guasti 100. L'unica cosa che cambiamo è quanti allarmi al giorno accettiamo.

```python
n, broken = 100_000, 100                                   # one fault every thousand hours
truth = np.r_[np.ones(broken), np.zeros(n - broken)]
score = np.r_[rng.normal(3.2, 1.0, broken), rng.normal(0, 1.0, n - broken)]   # a good detector
order = np.argsort(-score)
print("alarms a day   threshold   real among alarms   faults found")
for per_day in (0.1, 0.5, 2, 10):
    k = int(per_day * n / 24)
    found = truth[order[:k]].sum()
    print(f"{per_day:12} {score[order[k]]:11.2f} {found / k:19.0%} {found / broken:14.0%}")
```
```text
alarms a day   threshold   real among alarms   faults found
         0.1        2.69                 16%            68%
         0.5        2.04                  4%            84%
           2        1.39                  1%            92%
          10        0.21                  0%           100%
```

![Più allarmi trovano qualche guasto in più e moltissimo rumore in più](figures/budget.it.svg)

*A sinistra quanti allarmi al giorno si accettano. In rosso quelli veri.*

Con un allarme ogni dieci giorni trovi 68 guasti su 100, e un allarme su sei è vero. Passando a due al giorno i guasti trovati salgono a 92, ma ora è vero un allarme su cento. Quei 24 guasti in più sono costati quasi ottomila controlli inutili.

La soglia quindi non si sceglie guardando il modello. Si chiede a chi riceve gli allarmi: "quanti riuscite a controllarne **sul serio** in un giorno?", e si parte da lì.

### Passo 8: una telefonata, non sette

Un problema che dura sette ore genera sette allarmi. Per chi lavora è **un** problema. `incidents` unisce quelli vicini.

```python
def incidents(alarms, gap=6):
    """Joins alarms less than `gap` hours apart: one phone call, not twelve"""
    out = []
    for t in alarms:
        if out and t - out[-1][1] < gap: out[-1][1] = t
        else: out.append([t, t])
    return out

alarms = np.union1d(unusual, still)
for start, end in incidents(alarms):
    print(f"day {start // 24}, from {start % 24}:00 to {end % 24}:00, alarms: {end - start + 1}")
```
```text
day 50, from 3:00 to 3:00, alarms: 1
day 55, from 5:00 to 11:00, alarms: 7
```

Poche righe di codice che valgono più di molti modelli: otto allarmi sono diventati due messaggi, con l'inizio e la fine.

Per eseguirlo: `python learn.py run 20`.

## In produzione

### Con scikit-learn

I metodi della lezione sono già pronti, e ce n'è uno in più: la **one-class SVM**. È la SVM della lezione sui modi di imparare, ma con un gruppo solo: traccia un confine attorno ai dati normali.

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

detectors = {
    "isolation forest": IsolationForest(n_estimators=300, random_state=0),
    "LOF": LocalOutlierFactor(n_neighbors=30, novelty=True),   # novelty: for judging new rows
    "one-class SVM": OneClassSVM(nu=0.01, gamma=5),            # nu: share allowed outside
}
for name, detector in detectors.items():
    model = make_pipeline(StandardScaler(), detector).fit(X)
    limit = np.quantile(model.score_samples(check), 0.01)      # here LOW scores are the odd ones
    print(name, model.score_samples(faults) < limit)
```

Attenzione al segno: in scikit-learn è il punteggio **basso** a voler dire strano. Se te ne dimentichi, segnali proprio le ore più normali.

### Quale scegliere

| Metodo | Quando | Limite |
|---|---|---|
| **Soglia robusta** | Una colonna, primo tentativo | Non vede le combinazioni |
| **Mahalanobis** | Poche colonne, un gruppo solo | Vede solo ellissi |
| **Isolation forest** | Molte colonne, molti dati | Un taglio, una colonna: aiutala con feature che esprimano i legami |
| **LOF** | Gruppi con densità diverse | Lento con tanti dati, sensibile alla scala |
| **One-class SVM** | Dati puliti, confini curvi | Lenta oltre qualche decina di migliaia di righe |
| **Autoencoder** | Immagini, suoni, tante colonne legate | Va addestrato bene, e può imparare a ricostruire anche le anomalie |

### I dati di partenza sono puliti?

Cambia tutto, e i due casi hanno nomi diversi. Se i dati contengono già anomalie si parla di **outlier detection**, e serve un metodo che le sopporti: soglie robuste, isolation forest. Se hai solo ore sicuramente normali si parla di **novelty detection**, e vanno bene anche autoencoder e one-class SVM.

Nel dubbio togli i periodi vicini ai guasti noti e alle manutenzioni. Un autoencoder che ha visto troppe pompe rotte impara a ricostruire bene anche quelle.

### Un allarme deve spiegarsi

"Punteggio 0,71" non aiuta chi ha in mano la chiave inglese. Scrivi **quale** colonna ha contribuito di più e quanto dista dal solito: "alle 14 assorbe 14,5 kW, a questa velocità di solito ne assorbe 11". Con l'autoencoder basta guardare l'errore colonna per colonna.

### Dagli allarmi alle etichette

Metti due pulsanti accanto a ogni allarme: **vero problema** e **falso allarme**. Dopo qualche mese avrai le etichette che all'inizio mancavano, e potrai:

- misurare il rilevatore con le metriche che conosci: precision, recall, guasti trovati a parità di allarmi;
- addestrare un modello supervisionato sui guasti che si ripetono;
- tenere l'anomaly detection per tutto quello che non si è mai visto.

Contro le frodi è un'impostazione comune: i due sistemi lavorano uno accanto all'altro.

### Il normale cambia

D'estate la pompa scalda di più, dopo la manutenzione vibra meno. Ricalcola il normale a intervalli regolari, ma **senza farlo in automatico su tutto**: se il deterioramento è lento, un modello che si aggiorna ogni notte ci si abitua, e alla fine considera normale anche il guasto.

## Errori tipici

**Scegli la soglia prima di chiedere quanti allarmi sono sostenibili.** "Oltre 3 deviazioni" su 200 sensori controllati ogni minuto vuol dire centinaia di falsi allarmi al giorno. Dopo una settimana qualcuno spegne il sistema.

**Riporti l'accuracy.** Con un guasto ogni mille ore, un programma che dice sempre "tutto bene" ha il 99,9%. Usa precision e recall, oppure quanti guasti trovi con un certo numero di allarmi.

**Provi il metodo su anomalie inventate da te.** È facile trovare guasti disegnati per essere trovati, anche in questa lezione. Appena puoi, prova sugli incidenti veri del passato, anche se sono solo quattro.

**Confondi strano con sbagliato.** Il giorno del record di vendite è un'anomalia, e nessuno vuole che il sistema lo blocchi. L'anomaly detection dice "guarda qui", la decisione è di una persona.

**Ignori i dati mancanti.** Un sensore che non manda più niente spesso è il segnale più importante. Se riempi i buchi con la media, lo cancelli.

**Controlli mille cose e ti stupisci di trovare qualcosa.** Con mille sensori e una soglia che scatta una volta su mille, a ogni controllo devi aspettarti un falso allarme. È il problema dei tanti test insieme, visto nella lezione di statistica.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Anomaly detection | Cercare ciò che non somiglia al normale |
| Anomalia contestuale | Un valore normale nel momento sbagliato |
| Anomalia collettiva | Valori normali uno per uno, impossibili insieme |
| Masking | Le anomalie gonfiano le misure e si nascondono |
| Mediana e MAD | Centro e ampiezza che resistono ai valori estremi |
| Distanza di Mahalanobis | Uno z-score che tiene conto dei legami tra le colonne |
| Matrice di covarianza | La tabella che dice quanto le colonne si muovono insieme |
| Isolation forest | Conta quanti tagli casuali servono per isolare un punto |
| LOF | Confronta la folla attorno a un punto con quella attorno ai vicini |
| Autoencoder | Una rete che comprime e ricostruisce il proprio ingresso |
| One-class SVM | Un confine attorno ai soli dati normali |
| Outlier e novelty detection | Con le anomalie già nei dati, o solo in quelli futuri |
| Frequenza di base | Quanto è raro l'evento, prima di guardare i dati |
| Incidente | Più allarmi vicini, riuniti in un problema solo |

## Esercizio: Un allarme che non fa perdere tempo

Quattro pezzi per passare da una colonna di misure a un allarme utilizzabile.

- **`robust_z`** dice quanto è insolito ogni valore, senza farsi ingannare dai valori insoliti. *Suggerimento: mediana al posto della media, e 1,4826 volte la MAD al posto della deviazione standard. Se la MAD è zero, restituisci zero dove il valore coincide con la mediana e infinito altrove.*
- **`isolation_depth`** conta quanti tagli servono per isolare un punto. *Suggerimento: a ogni taglio tieni solo i punti dalla stessa parte di `x`.*
- **`threshold_for`** sceglie la soglia in base a quanti controlli puoi permetterti. *Suggerimento: ordina i punteggi del periodo normale dal più alto.*
- **`incidents`** unisce gli allarmi vicini in un solo episodio. *Suggerimento: confronta ogni allarme con l'ultimo dell'episodio aperto.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 20
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Cinque letture: 10, 11, 12, 11, 40. Calcola media, mediana e MAD, poi lo z-score robusto dell'ultima. *Suggerimento: le distanze dalla mediana sono 1, 0, 1, 0, 29.*
2. **Più vicini o meno?** Prova `lof` con `k` uguale a 2, 30 e 1.000. Con quale valore i guasti non si vedono più, e perché? *Suggerimento: di notte ci sono circa 600 ore su 2.000. Pensa a chi diventa "vicino" quando ne chiedi 1.000.*
3. **Il guasto lento.** Genera 1.000 ore nuove e aggiungi alla potenza una deriva di 0,002 kW all'ora. A che ora se ne accorge il LOF? E la media delle ultime 24 ore di "misurata meno attesa"? *Suggerimento: su una media di 24 ore il rumore si riduce di quasi cinque volte.*
4. **Due opinioni.** Unisci autoencoder e LOF in un solo rilevatore, con lo stesso numero totale di falsi allarmi. *Suggerimento: dividi ogni punteggio per il suo limite e prendi il massimo, poi ricalcola il limite sulle ore di `check`.*

**Hai finito quando** hai preso una serie vera, come i consumi di casa, i passi al giorno o le visite a un sito, hai trovato almeno tre anomalie e per ognuna sai dire che cosa era successo, compresa almeno una che non ricordavi.

## Mettiti alla prova

**1. Perché media e deviazione standard sono una cattiva scelta per trovare anomalie in dati che ne contengono già?**

- **A.** Perché sono lente da calcolare
- **B.** Perché le anomalie stesse le gonfiano, e così si nascondono
- **C.** Perché funzionano solo con più colonne

<details>
<summary>Risposta</summary>

**B.** Due pompe rotte su dieci portano la deviazione da 0,15 a 3. Mediana e MAD quasi non si muovono.

</details>

**2. Una pompa gira a 2.900 giri e consuma 9 kW. Tutti e due i valori si vedono ogni giorno. Perché è un'anomalia?**

- **A.** Non lo è
- **B.** Perché 9 kW è il massimo
- **C.** Perché a quella velocità dovrebbe consumarne circa 12

<details>
<summary>Risposta</summary>

**C.** È strana la combinazione. Una soglia per ogni colonna non può accorgersene.

</details>

**3. Su quale idea si basa l'isolation forest?**

- **A.** Un punto strano resta solo dopo pochi tagli casuali
- **B.** I punti strani hanno tanti vicini
- **C.** Si impara dalle etichette dei guasti passati

<details>
<summary>Risposta</summary>

**A.** Chi sta in mezzo alla folla ha bisogno di molti tagli per essere separato dagli altri.

</details>

**4. Un rilevatore trova il 92% dei guasti con 2 allarmi al giorno, ma solo 1 allarme su 100 è vero. Che cosa succede in fabbrica?**

- **A.** Il 92% dei guasti viene evitato
- **B.** Dopo una settimana nessuno guarda più gli allarmi
- **C.** Si riduce la manutenzione

<details>
<summary>Risposta</summary>

**B.** Un allarme quasi sempre falso viene ignorato. La prima cosa da decidere è quanti allarmi al giorno le persone possono davvero controllare.

</details>

**5. Dopo sei mesi hai 80 allarmi controllati, ognuno segnato come vero o falso. Che cosa conviene farne?**

- **A.** Cancellarli
- **B.** Usarli come etichette, per misurare il rilevatore e poi addestrare un modello supervisionato
- **C.** Alzare la soglia finché spariscono

<details>
<summary>Risposta</summary>

**B.** È il percorso normale: si parte senza etichette, il lavoro di ogni giorno le produce, e il problema diventa più facile.

</details>

## Per approfondire

- [scikit-learn: Novelty and Outlier Detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
- [Isolation Forest, Liu, Ting, Zhou](https://www.lamda.nju.edu.cn/publication/icdm08b.pdf)
- [PyOD: a Python library for anomaly detection](https://pyod.readthedocs.io/en/latest/)

---

[← 19. Serie temporali: prevedere i prossimi giorni](../19-time-series/README.it.md) &nbsp;·&nbsp; [21. Spiegare un modello: valori di Shapley, equità e regole →](../21-explainability-fairness/README.it.md)
