[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# I modi di imparare: la mappa del machine learning

Supervised, unsupervised, semi-supervised, self-supervised, reinforcement: cinque parole per una sola domanda, da dove arriva la risposta giusta. Le metti alla prova su un nastro di pesche, e intanto costruisci i tuoi primi due modelli: k-NN e SVM.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/11-learning-types/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/learning-types)

## A cosa serve

Una cooperativa raccoglie pesche. Arrivano su un nastro, e una macchina misura il colore e la durezza di ognuna. Adesso qualcuno ti chiede di "metterci il machine learning". Sembra una richiesta sola, ma guarda quante cose può voler dire:

1. un'esperta ha assaggiato 200 pesche e ha scritto "matura" o "acerba". Vuoi che la macchina **impari a fare come lei**;
2. nessuno ha assaggiato niente. Vuoi sapere **se ci sono tipi diversi** di pesche;
3. l'esperta ha avuto tempo solo per 6 pesche, ma sul nastro ne sono passate 10.000;
4. hai migliaia di foto senza nessuna scritta, e vuoi che un modello **impari com'è fatta una pesca**;
5. un braccio robotico deve prendere le pesche senza ammaccarle. Nessuno sa quanto deve stringere: **può solo provare**.

I dati sono sempre pesche. Quello che cambia è **da dove arriva la risposta giusta**, e da questo dipende tutto: che cosa puoi chiedere, quale metodo usare, come capire se funziona. Questi cinque casi sono i cinque modi di imparare di cui sentirai parlare di continuo, spesso con i nomi inglesi.

In questa lezione fai due cose. Disegni la mappa, così ogni lezione che segue avrà il suo posto. E costruisci i tuoi primi due modelli, **k-NN** e **SVM**: due idee molto diverse su che cosa voglia dire imparare da un esempio.

Ti servono la distanza tra vettori, il prodotto scalare, la standardizzazione e il gradient descent, tutti visti nel modulo di matematica.

## Come funziona

### Cinque modi, una domanda

La risposta giusta che accompagna un esempio si chiama **etichetta** (*label*). "Matura" è un'etichetta, e lo è anche "costa 200.000 euro". Ecco che cosa riceve ognuno dei cinque modi:

![Che cosa riceve ogni modo di imparare](figures/signals.it.svg)

*I cerchi colorati hanno la risposta, quelli grigi no.*

**Apprendimento supervisionato** (*supervised learning*). Ogni esempio ha la sua etichetta, come un libro di esercizi con le soluzioni. Si divide in due: se la risposta è una categoria si chiama **classificazione** (matura o acerba), se è un numero si chiama **regressione** (quanti giorni si conserva). È il più usato nelle aziende, e a lui dedicherai gran parte del percorso.

**Apprendimento non supervisionato** (*unsupervised learning*). Nessuna etichetta. Puoi cercare gruppi, comprimere i dati o segnalare gli elementi strani. Il difetto è che non esiste una risposta giusta con cui confrontarti, quindi è più facile raccontarsi una storia.

**Semi-supervised learning.** Poche etichette e tantissimi esempi senza. È la situazione normale nel mondo reale, perché i dati si accumulano da soli mentre le etichette le deve scrivere qualcuno.

**Self-supervised learning.** Nessuno scrive etichette: **si ricavano dai dati stessi**. Copri un pezzo della foto e chiedi al modello di ricostruirlo, oppure copri una parola e chiedi di indovinarla. Il compito in sé non interessa a nessuno, ma per riuscirci il modello deve capire com'è fatta una pesca, o come funziona una lingua. È così che nascono i grandi modelli linguistici.

**Reinforcement learning.** Non c'è un elenco di esempi: c'è qualcuno che **agisce**, e dopo ogni azione riceve un premio o una penalità. Sa com'è andata, ma non sa quale sarebbe stata la mossa migliore. E c'è un'altra differenza: i dati che raccoglie dipendono da quello che decide di fare.

| Se hai… | …parti da qui | Nel percorso |
|---|---|---|
| Esempi con la risposta | Supervisionato | Dalla prossima lezione |
| Solo esempi, e vuoi capirli | Non supervisionato | Clustering e PCA |
| Solo esempi, e cerchi quelli strani | Anomaly detection | Modulo sulla valutazione |
| Poche risposte e tanti esempi | Semi-supervised, self-supervised | Imparare con pochi dati etichettati |
| Qualcosa che agisce e può provare | Reinforcement learning | Il suo modulo |

I confini non sono rigidi. Un assistente come quelli che usi in chat è passato per tre di questi modi: ha letto miliardi di testi coprendo la parola successiva (self-supervised), ha studiato conversazioni scritte da persone (supervisionato), poi è stato premiato per le risposte migliori (reinforcement).

### Primo modello: chiedere ai vicini

Partiamo dal caso 1. Arriva una pesca nuova: colore 57, durezza 4,4. È matura? L'idea più semplice che esista è cercare, tra quelle già assaggiate, le **più simili**, e rispondere come loro.

![La pesca nuova chiede ai cinque vicini più simili](figures/neighbours.it.svg)

*Quattro vicini su cinque sono acerbi: la risposta è "acerba".*

Si chiama **k-nearest neighbours**, cioè "i $k$ vicini più vicini", **k-NN** per gli amici. In formula:

$$
\hat{y} = \text{la risposta più frequente tra i } k \text{ esempi con } \lVert x - x_i \rVert \text{ più piccola}
$$

- $x$ è la pesca nuova, un vettore con colore e durezza;
- $x_i$ è una delle pesche già assaggiate;
- $\lVert x - x_i \rVert$ è la distanza tra le due, quella della prima lezione;
- $\hat{y}$, che si legge "y cappuccio", è la previsione.

Non c'è nessun training. Il modello **è** l'archivio degli esempi, e tutto il lavoro si fa al momento della domanda.

### Quanti vicini?

Con $k = 1$ ti fidi di una pesca sola. Se quella era un caso strano, un'acerba molto rossa, sbagli anche tu. Con $k = 15$ i casi strani finiscono in minoranza.

![Un vicino solo insegue ogni caso strano, quindici vedono la forma generale](figures/k-choice.it.svg)

*A sinistra il confine è frastagliato, a destra è quasi una linea.*

Ma se esageri, e chiedi a 151 pesche su 200, senti il parere di pesche che non assomigliano per niente a quella nuova. Le due esagerazioni hanno un nome che ritroverai ovunque:

- **overfitting**: il modello ha imparato a memoria anche i casi strani ($k$ troppo piccolo);
- **underfitting**: il modello è troppo grossolano per vedere la forma vera ($k$ troppo grande).

Per scoprirlo serve un trucco semplice, che non dimenticherai più: si tengono da parte degli esempi che il modello non ha mai visto. Quelli usati per imparare sono il **training set**, quelli tenuti da parte il **test set**. Conta solo il voto preso sui secondi.

### L'unità di misura cambia i vicini

C'è una trappola. Prendi la pesca $P$, con colore 60 e durezza 3, e due candidate a essere sua vicina:

| | Colore | Durezza | Distanza da $P$ |
|---|--:|--:|--:|
| $A$, dura come un sasso | 61 | 7 | $\sqrt{1^2 + 4^2} = 4{,}1$ |
| $B$, quasi identica al tatto | 66 | 3,2 | $\sqrt{6^2 + 0{,}2^2} = 6{,}0$ |

Vince $A$, ed è assurdo: 6 punti di colore su 100 sono niente, 4 kg di durezza sono la differenza tra una pesca e un sasso. La colonna con i numeri grandi comanda sempre. La cura è la **standardizzazione** della lezione di statistica: togli la media e dividi per la deviazione standard. Se qui le deviazioni sono circa 15 e 1,5, le distanze diventano 2,7 per $A$ e 0,4 per $B$. Ora vince quella giusta.

### Secondo modello: la strada più larga

Il k-NN si porta dietro tutte le pesche. La **SVM** (*support vector machine*) fa il contrario: cerca una linea che separi i due gruppi, e poi gli esempi si possono buttare.

Di linee che separano ce ne sono tante. Quale scegli? La SVM risponde: quella che lascia **più spazio** da tutte e due le parti. Immagina di voler costruire una strada tra le pesche mature e quelle acerbe, la più larga possibile.

![La strada più larga tra pesche mature e acerbe](figures/street.it.svg)

*Le pesche con il bordo bianco sono sul ciglio della strada, dentro la strada o dal lato sbagliato.*

Il motivo è di buon senso: domani arriveranno pesche un po' diverse, e con una strada larga c'è più margine prima di sbagliare. La linea si scrive con un prodotto scalare, come il neurone che già conosci:

$$
\text{punteggio}(x) = w \cdot x + b
\qquad\qquad
\text{larghezza della strada} = \frac{2}{\lVert w \rVert}
$$

- $w$ sono i pesi, uno per colonna; $b$ è uno spostamento;
- punteggio positivo vuol dire "matura", negativo "acerba", zero è il centro della strada;
- i due cigli sono dove il punteggio vale $+1$ e $-1$.

La seconda formula sorprende: per allargare la strada bisogna **rimpicciolire i pesi**. Ha senso, perché con pesi piccoli il punteggio cresce lentamente, e bisogna fare più strada per passare da $-1$ a $+1$.

### Pagare chi sta dalla parte sbagliata

Le pesche vere sono mescolate, e nessuna strada è del tutto vuota. Allora si accetta qualche eccezione, facendola pagare. Scriviamo la risposta giusta come $s = +1$ per matura e $s = -1$ per acerba. La multa per ogni pesca è la **hinge loss**:

$$
\text{loss} = \max\big(0,\; 1 - s \cdot \text{punteggio}(x)\big)
$$

![Hinge loss: chi sta abbastanza lontano, dal lato giusto, non costa niente](figures/hinge.it.svg)

*In orizzontale il punteggio moltiplicato per la risposta giusta, che è +1 o −1.*

Tre esempi con una pesca matura, quindi $s = +1$:

- punteggio 2,5: la multa è $\max(0, 1 - 2{,}5) = 0$. È al sicuro;
- punteggio 0,4: la multa è $0{,}6$. Il lato è giusto, ma sta in mezzo alla strada;
- punteggio $-1$: la multa è $2$. È dal lato sbagliato.

Mettendo insieme le due cose, strada larga e poche multe, si ottiene quello che la SVM cerca di rendere più piccolo possibile:

$$
\underbrace{\tfrac{1}{2}\lVert w \rVert^2}_{\text{strada larga}} \;+\; C \sum_i \underbrace{\max\big(0,\, 1 - s_i\,(w \cdot x_i + b)\big)}_{\text{multa della pesca } i}
$$

$C$ decide quanto sono care le multe. Con $C$ grande la SVM si contorce pur di non lasciare nessuno dal lato sbagliato, e rischia l'overfitting. Con $C$ piccolo preferisce una strada larga e perdona di più.

C'è una conseguenza bellissima. Chi è al sicuro ha multa zero, quindi **non conta niente**: puoi toglierlo e la linea non si muove. Contano solo gli esempi vicini alla strada, i **support vector**, da cui il metodo prende il nome.

### Quando una linea non basta: il kernel

Cambiamo domanda: quali pesche si possono **vendere**? Non quelle dure, ma nemmeno quelle ormai molli. Le buone stanno in mezzo, e nessuna linea retta può isolare una fascia.

![Le pesche da vendere stanno in mezzo: una retta non può isolarle](figures/kernel.it.svg)

*In verde le pesche da vendere, in arancione quelle da scartare.*

La soluzione mescola le due idee della lezione. Invece di un peso per ogni colonna, si usa un peso per ogni **esempio**, e il punteggio dipende da quanto la pesca nuova gli assomiglia:

$$
\text{punteggio}(x) = \sum_i a_i\, s_i\, K(x_i, x) + b
\qquad\qquad
K(x_i, x) = e^{-\gamma \lVert x_i - x \rVert^2}
$$

- $K$ è il **kernel**, una misura di somiglianza: vale 1 per due pesche identiche e scende verso 0 allontanandosi. Con $\gamma = 1$, a distanza 1 vale 0,37 e a distanza 2 vale 0,02;
- $a_i$ è il peso dell'esempio $i$, e vale zero per tutti quelli che non sono support vector;
- $\gamma$ (gamma) dice quanto lontano arriva l'influenza di un esempio.

È come il k-NN, con due miglioramenti: i vicini contano di più se sono più vicini, e gli esempi inutili spariscono.

## Scriviamo il codice

### Passo 1: le pesche

`harvest` inventa le pesche. Le mature tendono a essere rosse e morbide, le acerbe verdi e dure, ma i due gruppi si sovrappongono, come nella realtà. Le prime 200 sono quelle assaggiate, le altre 2.000 arriveranno domani e serviranno solo per dare il voto.

```python
import numpy as np
rng = np.random.default_rng(3)

def harvest(n):
    """Peaches: colour from 0 (green) to 100 (red), firmness in kg. Label: is it ripe?"""
    ripe = rng.random(n) < 0.5
    colour = np.where(ripe, rng.normal(66, 13, n), rng.normal(48, 13, n))
    firmness = np.where(ripe, rng.normal(3.0, 0.9, n), rng.normal(5.6, 0.9, n))
    return np.c_[np.clip(colour, 0, 100), firmness], ripe.astype(int)

X, y = harvest(200)                                        # the expert has tasted these
X_new, y_new = harvest(2000)                               # these arrive tomorrow
for (colour, firmness), label in zip(X[:4], y):
    print(f"colour {colour:3.0f}   firmness {firmness:.1f} kg   {'ripe' if label else 'unripe'}")
```
```text
colour  68   firmness 3.3 kg   ripe
colour  79   firmness 3.0 kg   ripe
colour  50   firmness 4.1 kg   unripe
colour  42   firmness 5.8 kg   unripe
```

### Passo 2: k-NN in tre righe

La prima riga calcola la distanza di ogni pesca nuova da ogni pesca assaggiata, con il broadcasting. La seconda ordina e tiene i `k` più vicini. La terza fa votare: se la media delle risposte supera 0,5, ha vinto "matura".

```python
def knn(X, y, queries, k):
    """The most frequent answer among the k nearest examples"""
    d = ((queries[:, None] - X[None]) ** 2).sum(-1)        # every query from every example
    nearest = np.argsort(d, axis=1)[:, :k]
    return (y[nearest].mean(1) > 0.5).astype(int)

for k in (1, 5, 15, 51, 151):
    seen, new = (knn(X, y, A, k) == b for A, b in ((X, y), (X_new, y_new)))
    print(f"k = {k:3d}   on peaches already seen {seen.mean():6.1%}   on new ones {new.mean():.1%}")
```
```text
k =   1   on peaches already seen 100.0%   on new ones 90.5%
k =   5   on peaches already seen  92.5%   on new ones 90.3%
k =  15   on peaches already seen  87.5%   on new ones 86.4%
k =  51   on peaches already seen  78.0%   on new ones 76.5%
k = 151   on peaches already seen  75.0%   on new ones 74.8%
```

Con `k = 1` il voto sulle pesche già viste è 100%, e non significa nulla: ogni pesca trova se stessa.

Ma c'è qualcosa che non torna. Ci aspettavamo che 15 vicini fossero meglio di uno, e invece aumentando `k` va sempre **peggio**. Prima di dare la colpa al metodo, ricordati della trappola.

### Passo 3: la stessa scala

Media e deviazione si calcolano sulle 200 pesche assaggiate e si applicano, identiche, a quelle nuove.

```python
mean, std = X.mean(0), X.std(0)
Z, Z_new = (X - mean) / std, (X_new - mean) / std          # same scale for both columns
for k in (1, 15, 51):
    print(f"k = {k:2d}   raw columns {(knn(X, y, X_new, k) == y_new).mean():.1%}"
          f"   same scale {(knn(Z, y, Z_new, k) == y_new).mean():.1%}")
```
```text
k =  1   raw columns 90.5%   same scale 91.3%
k = 15   raw columns 86.4%   same scale 93.3%
k = 51   raw columns 76.5%   same scale 93.7%
```

Ecco il colpevole. Con le colonne grezze i "vicini" erano solo pesche dello stesso colore, e più ne chiedevi più entrava gente a caso. Sulla stessa scala 15 vicini battono il vicino singolo, 93,3% contro 91,3%, e anche 51 vanno bene.

Fissa bene questo episodio: il codice non dava errori, e la conclusione sbagliata ("meglio `k = 1`") sembrava ragionevole.

### Passo 4: la strada

`linear_svm` è gradient descent sulla formula della strada. `inside` trova le pesche che pagano una multa: solo loro entrano nell'aggiornamento. Il termine `w` da solo è la spinta a rimpicciolire i pesi, cioè ad allargare la strada.

```python
def linear_svm(X, y, C=1.0, steps=4000, lr=0.01):
    """The line with the widest street: gradient descent on the hinge loss"""
    s, w, b = 2 * y - 1, np.zeros(X.shape[1]), 0.0         # answers as -1 and +1
    for t in range(steps):
        inside = s * (X @ w + b) < 1                       # in the street, or on the wrong side
        step = lr / (1 + t / 400)                          # shorter and shorter steps
        w -= step * (w - C * (s[inside] @ X[inside]))
        b += step * C * s[inside].sum()
    return w, b

w, b = linear_svm(Z, y)
right = lambda w, b: ((Z_new @ w + b > 0) == y_new).mean()
support = (2 * y - 1) * (Z @ w + b) < 1.02                 # the peaches touching the street
width = 2 / np.linalg.norm(w)
print(f"weights {w.round(2)}, street {width:.2f} wide, new peaches {right(w, b):.1%}")
w2, b2 = linear_svm(Z[support], y[support])
print(f"only the {support.sum()} support vectors:"
      f" weights {w2.round(2)}, new peaches {right(w2, b2):.1%}")
```
```text
weights [ 0.68 -2.22], street 0.86 wide, new peaches 94.0%
only the 32 support vectors: weights [ 0.68 -2.22], new peaches 94.0%
```

Leggi i pesi: il colore spinge verso "matura" (0,68), la durezza spinge molto di più nella direzione opposta (−2,22). È un vantaggio che il k-NN non ha: il modello si può **raccontare**.

La seconda riga è la prova promessa. Abbiamo buttato 168 pesche su 200, tenendo solo le 32 vicine alla strada, e il risultato è **identico**.

### Passo 5: la fascia in mezzo

Ora la domanda è quali pesche si possono vendere: né dure né molli. `rbf` è il kernel. `kernel_svm` sistema il peso di un esempio alla volta: se il suo punteggio è lontano da quello che dovrebbe essere, lo corregge, restando tra 0 e `C`.

```python
def sellable(A): return ((A[:, 1] > 2.6) & (A[:, 1] < 5.2)).astype(int)    # neither hard nor mush

def rbf(A, B, gamma=1.0):                                  # 1 for twins, almost 0 for strangers
    return np.exp(-gamma * ((A[:, None] - B[None]) ** 2).sum(-1))

def kernel_svm(X, y, C=10, turns=60):
    """One weight for each example, instead of one for each column"""
    s, K, a = 2 * y - 1, rbf(X, X) + 1, np.zeros(len(X))
    for _ in range(turns):
        for i in range(len(X)):                            # adjust one example at a time
            gap = 1 - s[i] * (K[i] @ (a * s))
            a[i] = np.clip(a[i] + gap / K[i, i], 0, C)
    return lambda Q: ((rbf(Q, X) + 1) @ (a * s) > 0).astype(int), a

ok, ok_new = sellable(X), sellable(X_new)
w, b = linear_svm(Z, ok)
predict, a = kernel_svm(Z, ok)
print(f"always the most common answer {max(ok_new.mean(), 1 - ok_new.mean()):.1%}")
print(f"straight line                 {((Z_new @ w + b > 0) == ok_new).mean():.1%}")
print(f"SVM with kernel               {(predict(Z_new) == ok_new).mean():.1%}"
      f"   ({(a > 1e-6).sum()} support vectors out of {len(a)})")
print(f"15 nearest neighbours         {(knn(Z, ok, Z_new, 15) == ok_new).mean():.1%}")
```
```text
always the most common answer 50.5%
straight line                 71.3%
SVM with kernel               97.4%   (39 support vectors out of 200)
15 nearest neighbours         92.0%
```

La linea retta arriva al 71%, il kernel al 97%, e gli bastano 39 esempi su 200. Anche il k-NN se la cava bene, 92%, perché non ha mai avuto bisogno di linee.

### Passo 6: un sasso sul nastro, senza etichette

Finora hai usato le risposte dell'esperta. Adesso buttale: vuoi fermare il nastro quando passa **qualcosa di strano**. Nessuno ti ha dato esempi di cose strane. Però sai com'è fatta una pesca, quindi puoi misurare quanto ogni oggetto è **solo**: la distanza dal suo quinto vicino.

```python
belt = np.array([[60, 3.2], [45, 5.9], [52, 14.0], [95, 7.4]])           # a stone is on the belt
def loneliness(A, k=5):                                    # distance from the k-th nearest peach
    d = np.sqrt(((((A - mean) / std)[:, None] - Z[None]) ** 2).sum(-1))
    return np.sort(d, axis=1)[:, k - 1]

limit = np.quantile(loneliness(X_new), 0.999)
for item, far in zip(belt, loneliness(belt)):
    print(f"colour {item[0]:3.0f}, firmness {item[1]:4.1f}: distance {far:.2f}"
          f"   {'STOP THE BELT' if far > limit else 'fine'}")
```
```text
colour  60, firmness  3.2: distance 0.22   fine
colour  45, firmness  5.9: distance 0.19   fine
colour  52, firmness 14.0: distance 4.17   STOP THE BELT
colour  95, firmness  7.4: distance 1.85   STOP THE BELT
```

Il limite è scelto in modo che scatti per una pesca normale su mille. Il sasso (durezza 14) è lontanissimo da tutto. L'ultimo oggetto è più interessante: molto rosso e molto duro. Nessuno dei due valori è impossibile, ma **insieme** non si vedono mai. Potrebbe essere una pesca finta di plastica, o una nettarina finita nella cassa sbagliata.

La stessa distanza che prima serviva a classificare ora trova le anomalie, senza un'etichetta. Il metodo è lo stesso, è cambiata la domanda.

### Passo 7: il robot che impara stringendo

Ultimo caso: il braccio robotico. Ci sono cinque livelli di presa. In `intact` c'è la probabilità che la pesca resti intera, ma il robot non la conosce. Prova 25 volte a caso, poi usa quasi sempre la presa che finora è andata meglio. Una volta su dieci, però, ne prova un'altra.

```python
grip = [1, 2, 3, 4, 5]                                     # how hard the robot squeezes
intact = [0.10, 0.55, 0.90, 0.60, 0.15]                    # the robot does NOT know these numbers
tries, good = np.zeros(5), np.zeros(5)
for peach in range(500):
    if peach < 25 or rng.random() < 0.1: a = rng.integers(5)             # sometimes try at random
    else: a = np.argmax(good / np.maximum(tries, 1))       # otherwise the best so far
    tries[a] += 1
    good[a] += rng.random() < intact[a]                    # the reward: 1 if the peach is intact
print("grip     ", *[f"{g:5d}" for g in grip])
print("tries    ", *[f"{int(t):5d}" for t in tries])
print("estimate ", *[f"{v:5.0%}" for v in good / tries])
```
```text
grip          1     2     3     4     5
tries        14    12   430    27    17
estimate     7%   50%   88%   63%   18%
```

![Il robot trova la presa giusta provando](figures/grips.it.svg)

*Sopra ogni coppia di barre, quante volte il robot ha usato quella presa.*

Ha scoperto da solo che la presa giusta è la 3, e l'ha usata 430 volte su 500. Le stime delle altre sono imprecise, ma non importa: non gli servono.

Nota la differenza con tutto il resto della lezione. Nessuno gli ha dato un elenco di prese giuste. Per sapere qualcosa ha dovuto **rovinare qualche pesca**, e ogni prova è una scelta tra imparare e guadagnare. È il cuore del reinforcement learning, che ha un modulo tutto suo.

Per eseguirlo: `python learn.py run 11`.

## In produzione

### Con scikit-learn

Gli stessi due modelli, con la standardizzazione incorporata. Così media e deviazione si calcolano sempre sui dati giusti, e non puoi dimenticartene.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

models = {
    "k-NN": KNeighborsClassifier(n_neighbors=15),
    "linear SVM": SVC(kernel="linear", C=1.0),
    "SVM with kernel": SVC(kernel="rbf", C=10.0, gamma=1.0),
}
for name, model in models.items():
    model = make_pipeline(StandardScaler(), model).fit(X, y)
    print(name, model.score(X_new, y_new))
```

### Quando usarli davvero

| | k-NN | SVM |
|---|---|---|
| **Training** | Nessuno: basta salvare i dati | Lento oltre qualche decina di migliaia di righe, se c'è un kernel |
| **Risposta** | Lenta, confronta con tutto l'archivio | Veloce, usa solo i support vector |
| **Aggiungere un esempio** | Immediato | Bisogna riaddestrare |
| **Da regolare** | $k$ e la distanza | $C$, il kernel e $\gamma$ |
| **Dove brilla** | Ricerca di elementi simili | Pochi esempi e tante colonne |

Sulle tabelle aziendali oggi vince quasi sempre un terzo metodo, il gradient boosting, che incontrerai tra tre lezioni. Ma le due idee di oggi sono vivissime:

- **il k-NN è dietro ogni ricerca per somiglianza**: "prodotti simili", foto doppie, documenti da dare a un assistente. Cambia solo il modo di trasformare le cose in vettori;
- **l'idea del margine** torna nei modelli che imparano a tenere vicine le cose simili e lontane quelle diverse.

### Scegliere il modo giusto

Prima di scegliere un algoritmo, fai queste domande a chi ti commissiona il lavoro:

1. **Quale decisione prenderai con la risposta?** Se non lo sanno, spesso serve un'analisi, non un modello.
2. **Esiste già qualcuno che conosce la risposta giusta?** Se sì, quanto costa chiederglielo 500 volte?
3. **La risposta arriva da sola, dopo un po'?** Se il cliente disdice, lo scopri tra tre mesi. Sono etichette gratis, basta aspettare.
4. **Provare è permesso?** Un robot può ammaccare 50 pesche. Una banca non può concedere prestiti a caso per vedere come va.

Quasi sempre conviene riportare il problema al caso supervisionato, il più facile da valutare. Una settimana passata a etichettare rende spesso più di un mese passato su un metodo raffinato.

## Errori tipici

**Dimentichi la scala.** È l'errore del passo 2, e non dà nessun messaggio. Vale per tutti i metodi basati sulla distanza: k-NN, SVM, clustering. Gli alberi decisionali, invece, non ne risentono.

**Ti fidi del voto sui dati già visti.** Il 100% di `k = 1` non vuol dire nulla. Il primo numero da guardare è sempre quello su esempi mai visti.

**Chiami "non supervisionato" un problema per cui le etichette esistono.** Prima di rinunciare, chiedi: il servizio clienti, le fatture stornate, i resi. Spesso la risposta è già scritta in un altro sistema.

**Usi il k-NN con centinaia di colonne inutili.** Ogni colonna aggiunge distanza. Se la maggior parte è rumore, i vicini diventano casuali. Togli colonne, oppure riducile come vedrai nella lezione sulla PCA.

**Scegli `C` e `gamma` a occhio.** Con `gamma` enorme ogni esempio influenza solo se stesso, e la SVM diventa un k-NN con `k = 1`. Prova una griglia di valori e scegli guardando dati tenuti da parte.

**Vuoi usare il reinforcement learning perché è affascinante.** Se qualcuno può scrivere la risposta giusta, l'apprendimento supervisionato arriva prima, costa meno e non rompe niente.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Etichetta (label) | La risposta giusta che accompagna un esempio |
| Apprendimento supervisionato | Imparare da esempi con la risposta |
| Classificazione | Prevedere una categoria |
| Regressione | Prevedere un numero |
| Apprendimento non supervisionato | Cercare struttura in dati senza risposta |
| Semi-supervised | Poche etichette e molti esempi senza |
| Self-supervised | Le etichette si ricavano dai dati stessi |
| Reinforcement learning | Imparare agendo e ricevendo premi |
| Training set e test set | Gli esempi per imparare e quelli per dare il voto |
| k-NN | Rispondere come i `k` esempi più simili |
| Overfitting | Imparare a memoria anche i casi strani |
| Underfitting | Essere troppo grossolani per vedere la forma vera |
| SVM | Il modello che cerca la strada più larga tra due gruppi |
| Hinge loss | La multa per chi sta in mezzo alla strada o dal lato sbagliato |
| Support vector | Un esempio vicino alla strada: solo questi contano |
| Kernel | Una misura di somiglianza tra due esempi |

## Esercizio: Due modelli da zero: vicini e strada larga

Due modi opposti di imparare dagli stessi esempi: ricordarli tutti, oppure tenere solo una linea.

- **`same_scale`** porta le colonne sulla stessa scala. *Suggerimento: media e deviazione standard si calcolano solo su `X`, poi si usano anche per i dati nuovi. Una colonna sempre uguale avrebbe deviazione zero: in quel caso dividi per 1.*
- **`knn`** risponde come la maggioranza dei `k` vicini. *Suggerimento: a parità di voti vince la risposta che compare prima tra i vicini, partendo dal più vicino.*
- **`hinge_loss`** misura quanto una linea sbaglia, contando anche chi sta dentro la strada. *Suggerimento: `np.maximum(0, 1 - margine)`.*
- **`best_k`** sceglie `k` su dati messi da parte. *Suggerimento: se due valori vanno ugualmente bene, tieni il più grande: è il più prudente.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 11
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Tre pesche assaggiate, già sulla stessa scala: $(0, 0)$ matura, $(1, 0)$ acerba, $(0, 2)$ acerba. Che cosa risponde il k-NN per la pesca $(0{,}4,\ 0)$ con $k = 1$? E con $k = 3$? *Suggerimento: con $k = 3$ votano tutte.*
2. **Vicini che pesano.** Modifica `knn` in modo che ogni vicino voti con peso $1 / \text{distanza}$. Con `k = 51` migliora? *Suggerimento: aggiungi un numero piccolissimo alla distanza, per non dividere per zero.*
3. **Quanto costano le multe.** Addestra `linear_svm` con `C` uguale a 0,01, 1 e 100. Come cambiano la larghezza della strada e il numero di support vector? *Suggerimento: con `C = 100` abbassa il learning rate, altrimenti la discesa salta di qua e di là.*
4. **Che modo è?** Per ognuno di questi casi scrivi quale dei cinque modi useresti e da dove prenderesti le risposte: prevedere quanti clienti entreranno domani in un negozio; trovare bonifici insoliti; far decidere a un termostato quando accendersi; riconoscere la lingua di un messaggio. *Suggerimento: per uno di questi casi, due risposte diverse sono entrambe buone.*

**Hai finito quando** hai preso un problema del tuo lavoro o della tua vita, hai scritto in mezza pagina quale modo di imparare gli si adatta, da dove arriverebbero le etichette e quanto costerebbero, e un'altra persona ti ha fatto almeno un'obiezione a cui hai saputo rispondere.

## Mettiti alla prova

**1. Hai 50.000 foto di radiografie, ma solo 300 con la diagnosi scritta da un medico. Vuoi usarle tutte per riconoscere una malattia. Di che cosa si tratta?**

- **A.** Apprendimento semi-supervised
- **B.** Apprendimento non supervisionato
- **C.** Reinforcement learning

<details>
<summary>Risposta</summary>

**A.** Poche risposte e tanti esempi senza risposta: è la definizione di semi-supervised.

</details>

**2. Un k-NN con k = 1 non sbaglia mai sui dati già visti. Che cosa ne concludi?**

- **A.** Che è il modello migliore
- **B.** Che i dati sono facili
- **C.** Niente: ogni esempio ha come vicino più vicino se stesso

<details>
<summary>Risposta</summary>

**C.** Sui dati già visti sta solo copiando la risposta. Conta il risultato sui dati nuovi.

</details>

**3. Perché le due colonne vanno portate sulla stessa scala prima di usare k-NN?**

- **A.** Per rendere il calcolo più veloce
- **B.** Perché altrimenti nella distanza conta quasi solo la colonna con i numeri grandi
- **C.** Perché k-NN non accetta i numeri con la virgola

<details>
<summary>Risposta</summary>

**B.** Il colore va da 0 a 100, la durezza da 1 a 8: senza standardizzare, la durezza quasi sparisce.

</details>

**4. Togli dal training tutte le pesche che non sono support vector e riaddestri la SVM. Che cosa cambia?**

- **A.** La linea si sposta verso il centro
- **B.** Il modello peggiora, perché ha meno dati
- **C.** Niente: la linea resta la stessa

<details>
<summary>Risposta</summary>

**C.** Chi è lontano dalla strada, dal lato giusto, ha loss zero e non spinge la linea da nessuna parte.

</details>

**5. Che cosa distingue il reinforcement learning dall'apprendimento supervisionato?**

- **A.** Usa sempre una rete neurale
- **B.** Sai solo quanto è andata bene la tua scelta, non quale fosse quella giusta
- **C.** Non ha bisogno di dati

<details>
<summary>Risposta</summary>

**B.** Il robot scopre che la pesca si è ammaccata, ma nessuno gli dice quale presa avrebbe funzionato. Deve provare.

</details>

## Per approfondire

- [scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
- [scikit-learn: Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [A Few Useful Things to Know About Machine Learning, Pedro Domingos](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf)

---

[← 10. Git, ambienti e test: lavorare senza paura di rompere tutto](../../01-the-maths-you-need/10-git-testing/README.it.md) &nbsp;·&nbsp; [12. Regressione lineare: prevedere un numero →](../12-linear-regression/README.it.md)
