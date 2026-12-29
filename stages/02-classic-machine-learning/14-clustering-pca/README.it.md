[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Clustering e PCA: trovare gruppi senza etichette

Che tipi di clienti abbiamo? Nessuno ha scritto la risposta nei dati. Costruisci k-means e PCA da zero e impari a capire quando i gruppi esistono davvero e quando te li stai immaginando.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/14-clustering-pca/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/clustering-pca)

## A cosa serve

La responsabile marketing di una palestra ti chiede: "Che tipi di iscritti abbiamo?". Hai una tabella con visite, spesa e orari. Non c'è nessuna colonna "tipo", perché nessuno sa quali siano. È proprio quello che vuole sapere da te.

Finora ogni esempio aveva la risposta giusta: il prezzo della casa, frode o no. Era **apprendimento supervisionato**. Ora passiamo all'altra zona della mappa, l'**apprendimento non supervisionato**: le risposte non ci sono, e le domande diventano due:

- ci sono **gruppi** di elementi simili? È il **clustering**;
- posso descrivere questi dati con **meno numeri**, senza perdere molto? È la **riduzione delle dimensioni**, e il metodo classico si chiama **PCA**.

Sono strumenti comodi per esplorare, ma hanno un difetto pericoloso: **una risposta la danno sempre**. Se nei dati non c'è nessun gruppo, l'algoritmo te ne restituisce quattro lo stesso, con tanto di grafico colorato. Su quei quattro gruppi qualcuno costruirà una campagna.

Per questo in questa lezione passerai metà del tempo a costruire i metodi e l'altra metà a dubitare dei risultati. Ti servono la lezione sulla distanza tra vettori e quella sulla SVD, nell'algebra lineare.

## Come funziona

### K-means: due mosse, ripetute

Mettiamo ogni iscritto su un grafico: visite al mese in orizzontale, spesa in verticale. Vogliamo due gruppi. **K-means** parte con due punti qualsiasi, i **centri**, e ripete due mosse:

1. **assegna** ogni persona al centro più vicino;
2. **sposta** ogni centro nella media delle sue persone.

![Tre giri di k-means](figures/turns.it.svg)

*Le croci sono i centri. Partono mal messi, tutti e due in basso, e in due giri trovano il loro posto.*

Quando nessuno cambia più gruppo, si è finito. Il nome viene da qui: *k* è il numero di gruppi, *means* sono le medie.

Quello che l'algoritmo cerca di rendere piccolo si chiama **inerzia**: la somma delle distanze al quadrato tra ogni punto e il suo centro.

$$
\text{inerzia} = \sum_{i=1}^{n} \lVert x_i - c_{g(i)} \rVert^2
$$

$x_i$ è una persona, $g(i)$ è il suo gruppo, $c_{g(i)}$ è il centro di quel gruppo. Tutte e due le mosse possono solo abbassare l'inerzia, quindi l'algoritmo si ferma sempre. Attenzione però: si ferma in *un* minimo, non per forza nel migliore.

### Partire bene

Se due centri partono dentro lo stesso gruppo, possono restarci per sempre, mentre altri due gruppi si dividono un centro solo. I rimedi sono due, e si usano insieme:

- **k-means++**: il primo centro è a caso, i successivi si estraggono con probabilità più alta per i punti lontani da quelli già scelti;
- **più tentativi**: si riparte dieci volte e si tiene il risultato con l'inerzia più bassa.

### Quanti gruppi?

Tocca a te dirlo all'algoritmo, e l'inerzia non aiuta: **scende sempre** quando aggiungi gruppi. Con un gruppo per ogni persona vale zero.

Una misura migliore è la **silhouette**. Per ogni persona si calcolano due distanze medie: $a$, dalle persone del suo gruppo, e $b$, da quelle del gruppo più vicino.

$$
s = \frac{b - a}{\max(a, b)}
$$

Vicino a 1: la persona sta bene dov'è. Vicino a 0: è a cavallo tra due gruppi. Negativa: è finita nel gruppo sbagliato. Se in media le tue persone distano 2 tra loro e 8 dal gruppo accanto, $s = 6/8 = 0{,}75$.

![Inerzia e silhouette al variare del numero di gruppi](figures/how-many.it.svg)

*L'inerzia scende sempre, anche se con un "gomito" a 4. La silhouette ha un massimo proprio lì.*

### I gruppi esistono davvero?

Ecco il punto che quasi tutti saltano.

![K-means su gruppi veri e su puro rumore](figures/noise.it.svg)

*A sinistra quattro gruppi veri. A destra una nuvola unica, tagliata a fette come una torta.*

A destra non c'è niente da trovare, eppure il risultato è ordinato, colorato e con gruppi di dimensioni simili. Tre controlli per non cascarci:

| Controllo | Domanda | Come si fa |
|---|---|---|
| **Separazione** | I gruppi sono staccati? | Silhouette, e un'occhiata al grafico |
| **Stabilità** | Con altri dati escono gli stessi gruppi? | Si ripete su due metà e si confronta |
| **Utilità** | Qualcuno farebbe cose diverse con ciascun gruppo? | Si chiede a chi li userà |

Il terzo è il più importante. Gruppi un po' sfumati ma utili valgono più di gruppi perfetti che non cambiano nessuna decisione.

### La PCA: guardare dalla direzione giusta

Ora l'altra domanda. Di ogni persona conosci velocità di corsa, battito a riposo, passi al giorno e altezza. Le prime tre raccontano in fondo la stessa cosa: quanto è in forma. Potresti riassumerle in un numero solo?

La **PCA** (*Principal Component Analysis*, analisi delle componenti principali) cerca la direzione lungo la quale i punti si allargano di più. Pensa all'ombra di una bicicletta: di lato la riconosci, di fronte è solo una linea. La PCA trova il lato da cui l'ombra dice di più.

![La direzione in cui i punti si allargano di più](figures/direction.it.svg)

*Proiettando sulla freccia arancione si perde poco. Proiettando su quella verde si perderebbe quasi tutto.*

La prima **componente** è quella con la varianza più grande. La seconda è la migliore tra quelle perpendicolari alla prima, e così via. Se $\tilde{X}$ sono i dati a cui hai tolto la media, le direzioni si trovano con la SVD, che conosci:

$$
\tilde{X} = U\,S\,V^\top
$$

Le righe di $V^\top$ sono le direzioni. I numeri in $S$ dicono quanto i dati si allargano lungo ciascuna, e la quota di varianza spiegata dalla direzione $j$ è:

$$
\frac{s_j^2}{s_1^2 + s_2^2 + \dots}
$$

Per comprimere si proiettano i dati sulle prime direzioni: $\tilde{X} V_k$, dove $V_k$ ha come colonne le prime $k$ direzioni.

### Prima di tutto, la stessa scala

I passi al giorno vanno da 2.000 a 15.000, la velocità da 6 a 18. Per la PCA, che cerca la varianza, i passi sono mille volte più importanti. Non perché lo siano: per via dell'unità di misura.

![Il peso di ogni colonna nella prima direzione](figures/scale.it.svg)

*Con le unità originali la prima direzione è "i passi" e basta. Con la stessa scala, le tre misure della forma fisica contano uguale e l'altezza zero.*

Vale lo stesso per k-means, che usa le distanze. Quindi **standardizza**, a meno che le colonne non abbiano già la stessa unità.

### Quando le colonne sono troppe

Con centinaia di colonne succede una cosa strana: tutti i punti diventano quasi ugualmente lontani tra loro.

![La distribuzione delle distanze con 2, 20 e 500 colonne](figures/crowded.it.svg)

*Con 2 colonne ci sono vicini e lontani. Con 500 le distanze sono tutte tra 8,5 e 10.*

È la **maledizione della dimensionalità**. "Il più vicino" non vuol dire quasi più niente, e un metodo basato sulle distanze gira a vuoto. Per questo con testi e immagini prima si riducono le dimensioni, poi si raggruppa.

## Scriviamo il codice

### Passo 1: k-means a mano

Sei iscritti e due centri messi male apposta: le prime due persone, che appartengono allo stesso gruppo. `A[:, None] - B[None]` è il broadcasting: calcola tutte le differenze tra ogni persona e ogni centro.

```python
import numpy as np

visits = np.array([1, 2, 2, 9, 10, 11])                    # visits a month
spend = np.array([12, 15, 10, 40, 45, 38])                 # euros per visit
people = np.c_[visits, spend].astype(float)

def distances(A, B):                                       # squared, every row from every centre
    return ((A[:, None] - B[None]) ** 2).sum(-1)

centres = people[[0, 1]]                                   # start from two people, badly chosen
for turn in range(4):
    group = distances(people, centres).argmin(1)           # 1. everyone to the nearest centre
    print(f"turn {turn}: groups {group}, centres {centres.round(1).tolist()}")
    centres = np.array([people[group == j].mean(0) for j in (0, 1)])   # 2. centres to the middle
```
```text
turn 0: groups [0 1 0 1 1 1], centres [[1.0, 12.0], [2.0, 15.0]]
turn 1: groups [0 0 0 1 1 1], centres [[1.5, 11.0], [8.0, 34.5]]
turn 2: groups [0 0 0 1 1 1], centres [[1.7, 12.3], [10.0, 41.0]]
turn 3: groups [0 0 0 1 1 1], centres [[1.7, 12.3], [10.0, 41.0]]
```

Al primo giro la seconda persona è finita con i frequentatori assidui, perché il centro era proprio lei. Al secondo si è già corretta. Dal terzo in poi non cambia più niente.

### Passo 2: quanto conta la partenza

Creiamo quattro gruppi veri da 80 punti e lanciamo l'algoritmo 50 volte, con un solo tentativo per volta. `p=d / d.sum()` dà a ogni punto una probabilità proporzionale alla distanza dal centro più vicino.

```python
rng = np.random.default_rng(1)

def kmeans(X, k, restarts=10, turns=50, spread_out=True):
    best = (np.inf, None)
    for _ in range(restarts):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                                  # far points are more likely to be chosen
            d = distances(X, C).min(1) if spread_out else np.ones(len(X))
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(turns):
            g = distances(X, C).argmin(1)
            C = np.array([X[g == j].mean(0) if (g == j).any() else C[j] for j in range(k)])
        inertia = distances(X, C).min(1).sum()
        if inertia < best[0]:
            best = (inertia, C)
    return best

true_centres = np.array([[0, 0], [6, 0], [0, 6], [6, 6]])
blobs = np.concatenate([c + rng.normal(size=(80, 2)) for c in true_centres])
for name, spread_out in {"random start": False, "k-means++": True}.items():
    results = [kmeans(blobs, 4, restarts=1, spread_out=spread_out)[0] for _ in range(50)]
    print(f"{name:12s} best {min(results):.0f}, worst {max(results):.0f}, "
          f"good starts {np.mean(np.array(results) < 1.05 * min(results)):.0%}")
```
```text
random start best 580, worst 2004, good starts 88%
k-means++    best 580, worst 1905, good starts 98%
```

Partendo a caso, circa una volta su otto il risultato è pessimo: inerzia oltre tre volte più alta. Con k-means++ succede una volta su cinquanta. Con dieci tentativi praticamente mai.

### Passo 3: scegliere il numero di gruppi

```python
def silhouette(X, group):
    D = np.sqrt(distances(X, X))
    scores = []
    for i in range(len(X)):
        same = group == group[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)      # average distance from its own group
        b = min(D[i, group == j].mean() for j in set(group) if j != group[i])   # nearest other
        scores.append((b - a) / max(a, b))
    return np.mean(scores)

for k in range(2, 8):
    inertia, C = kmeans(blobs, k)
    group = distances(blobs, C).argmin(1)
    print(f"{k} groups: inertia {inertia:5.0f}, silhouette {silhouette(blobs, group):.2f}")
```
```text
2 groups: inertia  3364, silhouette 0.47
3 groups: inertia  1951, silhouette 0.54
4 groups: inertia   580, silhouette 0.69
5 groups: inertia   498, silhouette 0.61
6 groups: inertia   455, silhouette 0.52
7 groups: inertia   406, silhouette 0.43
```

L'inerzia continua a scendere anche dopo il 4. La silhouette invece sale fino a 0,69 e poi cala: dividere in due un gruppo vero mette vicini di casa in gruppi diversi.

### Passo 4: il test di stabilità

Dividiamo i dati in due metà a caso, troviamo i centri su ciascuna, poi assegniamo **tutti** i punti con entrambi. Non possiamo confrontare i numeri dei gruppi, perché il "gruppo 0" di una metà può essere il "gruppo 3" dell'altra. Confrontiamo le coppie: queste due persone stanno insieme in entrambi i casi?

```python
def stability(X, k, rounds=10):
    scores = []
    for _ in range(rounds):
        order = rng.permutation(len(X))
        half = len(X) // 2
        a, b = (distances(X, kmeans(X[part], k)[1]).argmin(1)
                for part in (order[:half], order[half:]))
        A, B = a[:, None] == a, b[:, None] == b            # which pairs are together?
        scores.append((A & B).sum() / (A | B).sum())
    return np.mean(scores)

noise = rng.normal(size=(320, 2)) * 3                      # one cloud, no groups at all
for name, X in {"four groups": blobs, "pure noise": noise}.items():
    group = distances(X, kmeans(X, 4)[1]).argmin(1)
    print(f"{name:11s} silhouette {silhouette(X, group):.2f}, stability {stability(X, 4):.2f}, "
          f"sizes {np.bincount(group)}")
```
```text
four groups silhouette 0.69, stability 0.98, sizes [80 81 79 80]
pure noise  silhouette 0.34, stability 0.43, sizes [87 72 92 69]
```

Sul rumore i gruppi hanno dimensioni ragionevoli, e a prima vista sembrano plausibili. La stabilità però crolla da 0,98 a 0,43: con altri dati i tagli finiscono altrove. È il segnale che stavi guardando figure tra le nuvole.

### Passo 5: la PCA con e senza la stessa scala

Creiamo 500 persone con una forma fisica nascosta, che influenza velocità, battito e passi. L'altezza non c'entra.

```python
n = 500
fitness = rng.normal(size=n)                               # hidden: nobody measured it
speed = 12 + 2.0 * fitness + rng.normal(0, 0.7, n)         # km/h
pulse = 62 - 7 * fitness + rng.normal(0, 3, n)             # beats per minute at rest
steps = 8000 + 2500 * fitness + rng.normal(0, 900, n)      # steps a day
height = rng.normal(170, 9, n)                             # cm, unrelated
data = np.c_[speed, pulse, steps, height]

def pca(X):
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return S ** 2 / (S ** 2).sum(), Vt                     # share of variance, directions

share, directions = pca(data)
print("raw data:    share", share.round(3), "first direction", np.abs(directions[0]).round(2))
Z = (data - data.mean(0)) / data.std(0)
share, directions = pca(Z)
print("same scale:  share", share.round(3), "first direction", np.abs(directions[0]).round(2))
```
```text
raw data:    share [1. 0. 0. 0.] first direction [0. 0. 1. 0.]
same scale:  share [0.675 0.25  0.045 0.03 ] first direction [0.58 0.57 0.58 0.03]
```

Con le unità originali la prima direzione è fatta solo di passi e "spiega il 100%": un numero bellissimo e del tutto inutile. Con la stessa scala, velocità, battito e passi pesano 0,58, 0,57 e 0,58. La seconda direzione, con il 25%, è l'altezza.

### Passo 6: comprimere, e scoprire chi non torna

Usiamo la prima direzione come "indice di forma" e lo confrontiamo con quella vera, che di solito non conosceresti. Poi ricostruiamo i dati da 1, 2 o 3 numeri. `Z @ directions[:k].T` comprime, `codes @ directions[:k]` torna indietro.

```python
first = Z @ directions[0]                                  # four numbers become one
print("link with the hidden fitness:", abs(np.corrcoef(first, fitness)[0, 1]).round(2))
for k in (1, 2, 3):
    codes = Z @ directions[:k].T                           # compress
    back = codes @ directions[:k]                          # rebuild
    print(f"{k} numbers per person: lost {((Z - back) ** 2).sum() / (Z ** 2).sum():.1%}")

odd = np.array([[16.0, 78.0, 13000.0, 171.0]])             # very fast, but with a high pulse
z = (odd - data.mean(0)) / data.std(0)
gap = lambda A: ((A - A @ directions[:2].T @ directions[:2]) ** 2).sum(1)
print(f"rebuilding error: usually below {np.quantile(gap(Z), 0.99):.2f}, here {gap(z)[0]:.2f}")
```
```text
link with the hidden fitness: 0.97
1 numbers per person: lost 32.5%
2 numbers per person: lost 7.5%
3 numbers per person: lost 3.0%
rebuilding error: usually below 1.45, here 12.34
```

La correlazione con la forma vera è 0,97: la PCA ha ritrovato una grandezza che **nessuno aveva misurato**. Con due numeri invece di quattro si perde solo il 7,5%.

L'ultima riga mostra un uso molto pratico. Una persona corre a 16 km/h e ha 78 battiti a riposo. Nessuno dei due valori è assurdo da solo, ma insieme non hanno senso, e l'errore di ricostruzione lo rivela: 12,34 contro un limite di 1,45. Così si trovano sensori guasti e dati sospetti.

### Passo 7: troppe colonne

```python
for columns in (2, 20, 500):
    X = rng.uniform(size=(500, columns))
    d = np.sqrt(distances(X[:1], X[1:]))[0]
    print(f"{columns:3d} columns: nearest {d.min():.2f}, farthest {d.max():.2f}, "
          f"ratio {d.max() / d.min():.1f}")
```
```text
  2 columns: nearest 0.01, farthest 1.08, ratio 138.5
 20 columns: nearest 1.06, farthest 2.41, ratio 2.3
500 columns: nearest 8.46, farthest 9.63, ratio 1.1
```

Con 2 colonne il punto più lontano dista 138 volte il più vicino. Con 500 appena 1,1 volte: tutti sono "lontani uguale".

Per eseguirlo: `python learn.py run 14`.

## In produzione

### Con scikit-learn

La standardizzazione, la PCA e il clustering stanno in una sola pipeline. `PCA(0.9)` tiene quante direzioni servono per spiegare il 90% della varianza.

```python
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), PCA(0.9), KMeans(n_clusters=4, n_init=10, random_state=0))
groups = model.fit_predict(X)

codes = model[:-1].transform(X)                            # everything except the last step
groups2 = HDBSCAN(min_cluster_size=30).fit_predict(codes)  # -1 means "in no group"
```

### Quale metodo di clustering?

| Metodo | Punto di forza | Limite |
|---|---|---|
| **K-means** | Velocissimo, facile da spiegare | Vuole gruppi rotondi e devi dirgli quanti sono |
| **Gaussian mixture** | Gruppi ovali, e una probabilità per ogni gruppo | Più delicato da addestrare |
| **Gerarchico** | Un albero di somiglianze, da tagliare dove vuoi | Lento oltre qualche migliaio di righe |
| **HDBSCAN** | Trova da solo quanti gruppi ci sono e lascia fuori gli isolati | Va regolato, e può scartare molti punti |

### Testi e immagini

La ricetta tipica ha quattro passaggi: trasforma ogni testo in un **embedding**, cioè un vettore che ne rappresenta il significato; riduci le dimensioni; raggruppa; leggi una decina di esempi per gruppo e dagli un nome. Il nome può proporlo un LLM, ma controllalo tu.

### Dai gruppi a qualcosa che la gente usa

- Dai a ogni gruppo un nome che si capisca, come "chi viene solo a gennaio", non "cluster 3".
- Descrivilo con due o tre numeri: quanti sono, in che cosa differiscono dalla media.
- Se i gruppi alimentano un processo, **congela i centri**. Se li ricalcoli ogni notte, i clienti cambiano gruppo senza aver fatto niente e nessuno si fida più.
- Decidi in anticipo quando rifarli: ogni sei mesi, o quando troppi clienti nuovi finiscono lontano da tutti i centri.

### Vedere tanti dati in due dimensioni

Per i grafici si usano spesso **t-SNE** e **UMAP**, che mostrano gruppi più separati della PCA. Sono utili per esplorare, ma deformano: la dimensione delle macchie e la distanza tra loro non hanno un significato affidabile. Non usarli come input per il clustering senza aver controllato i risultati sui dati di partenza.

## Errori tipici

**Racconti una storia sul rumore.** Quattro gruppi, quattro colori, quattro nomi simpatici: è convincente anche quando non c'è niente. Prima di dare i nomi, fai il test di stabilità.

**Dimentichi la scala.** Con la spesa in euro e le visite in unità, i gruppi si formano solo in base alla spesa. Standardizza e controlla quali colonne differiscono davvero tra i gruppi.

**Cerchi gruppi con forme che k-means non può vedere.** Due anelli uno dentro l'altro, o strisce lunghe e strette: k-means li taglia a metà. Guarda i dati in due dimensioni e prova HDBSCAN.

**Scegli il numero di gruppi "a occhio" dal gomito.** Spesso il gomito non si vede, e ognuno lo mette dove gli fa comodo. Usa silhouette, stabilità e il parere di chi userà i gruppi.

**Pensi che la varianza più grande sia quella che conta.** La PCA non sa che cosa vuoi prevedere. Una direzione con l'1% della varianza può essere proprio quella che distingue i clienti che se ne vanno.

**Calcoli media e direzioni anche sui dati di test.** Sono parametri imparati, come i pesi di un modello. Si calcolano sul training set e si applicano così come sono ai dati nuovi.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Apprendimento non supervisionato | Imparare da dati senza la risposta giusta |
| Clustering | Raggruppare elementi simili |
| Centro (o centroide) | Il punto medio di un gruppo |
| K-means | L'algoritmo che alterna assegnazione e spostamento dei centri |
| Inerzia | La somma delle distanze al quadrato dai centri |
| k-means++ | Una partenza che sceglie centri lontani tra loro |
| Silhouette | Quanto un punto sta meglio nel suo gruppo che in quello accanto |
| Stabilità | Quanto i gruppi si ripetono cambiando i dati |
| PCA | Il metodo che trova le direzioni in cui i dati variano di più |
| Componente principale | Una di quelle direzioni |
| Varianza spiegata | La quota di variabilità conservata da una componente |
| Errore di ricostruzione | Quanto si perde comprimendo e tornando indietro |
| Maledizione della dimensionalità | Con tante colonne le distanze diventano tutte simili |

## Esercizio: Partire bene, e trovare chi non torna

- **`kmeans_pp`** sceglie i centri di partenza. Il primo è una riga a caso; ogni altro si estrae con probabilità proporzionale alla distanza al quadrato dal centro più vicino tra quelli già scelti. *Suggerimento: `rng.choice(len(X), p=...)`, e attento al caso in cui tutte le distanze valgono zero.*
- **`PCA.fit`** impara la media, le direzioni e la quota di varianza di ciascuna. Il segno di una direzione è arbitrario, quindi lo fissiamo: l'elemento più grande in valore assoluto deve essere positivo. *Suggerimento: usa `np.linalg.svd` sui dati a cui hai tolto la media.*
- **`PCA.transform`** comprime dati nuovi usando la media **imparata**, non quella dei dati nuovi.
- **`PCA.reconstruction_error`** comprime, torna indietro e misura quanto si è perso, riga per riga. I valori alti segnalano righe insolite.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 14
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Quattro punti su una retta: 1, 2, 8, 9. Parti con i centri in 1 e 2 e fai due giri di k-means con carta e penna. *Suggerimento: dopo il primo giro i centri sono 1 e 6,33.*
2. **Cambia la scala.** Nel passo 1 moltiplica la spesa per 100 e poi dividila per 100. I gruppi cambiano? Dopo aver standardizzato? *Suggerimento: per vederlo meglio aggiungi una persona che viene spesso ma spende poco.*
3. **Gli anelli.** Crea due anelli di punti, uno di raggio 1 e uno di raggio 5, e lancia k-means con 2 gruppi. Poi prova `HDBSCAN`. *Suggerimento: un punto dell'anello è `(r·cos t, r·sin t)` con `t` a caso tra 0 e 2π.*
4. **Rumore o no?** Fatti preparare da qualcuno due file, uno con gruppi veri e uno senza, e scopri quale è quale usando solo silhouette e stabilità. *Suggerimento: calcola la stabilità per diversi valori di `k`.*

**Hai finito quando** hai raggruppato almeno 500 elementi veri, come recensioni, canzoni o spese, e una persona che non conosce il progetto, leggendo cinque esempi per gruppo, dà nomi simili ai tuoi in almeno tre gruppi su quattro.

## Mettiti alla prova

**1. Lanci k-means con 4 gruppi su dati completamente casuali. Che cosa ottieni?**

- **A.** Un errore
- **B.** Quattro gruppi, come avevi chiesto
- **C.** Un gruppo solo

<details>
<summary>Risposta</summary>

**B.** L'algoritmo divide sempre. Sta a te controllare che i gruppi siano stabili e che servano a qualcosa.

</details>

**2. Aggiungendo gruppi l'inerzia scende. Vuol dire che il risultato migliora?**

- **A.** Sì, più bassa è meglio è
- **B.** Solo se i dati sono tanti
- **C.** No, scende sempre: con un gruppo per ogni punto vale zero

<details>
<summary>Risposta</summary>

**C.** Per scegliere quanti gruppi servono misure diverse, come la silhouette e la stabilità, oltre al buon senso.

</details>

**3. Perché conviene standardizzare prima della PCA?**

- **A.** Perché una colonna con numeri grandi, come i passi al giorno, coprirebbe tutte le altre
- **B.** Perché la PCA accetta solo numeri positivi
- **C.** Per usare meno memoria

<details>
<summary>Risposta</summary>

**A.** La PCA cerca dove i dati variano di più, e la varianza dipende dall'unità di misura.

</details>

**4. Una persona corre a 16 km/h ma ha 78 battiti a riposo. Prese da sole, le due misure sono normali. Come fa la PCA a segnalarla?**

- **A.** Non può farlo
- **B.** Ricostruendola da pochi numeri: chi non segue lo schema degli altri viene ricostruito male
- **C.** Guardando solo la velocità

<details>
<summary>Risposta</summary>

**B.** La PCA ha imparato che velocità alta e battito basso vanno insieme. Chi rompe questa regola ha un errore di ricostruzione grande.

</details>

**5. Con 500 colonne casuali, il punto più vicino e il più lontano sono quasi alla stessa distanza. Che cosa ne ricavi?**

- **A.** Che i dati sono sbagliati
- **B.** Che k-means funziona meglio
- **C.** Che prima di raggruppare conviene ridurre le dimensioni

<details>
<summary>Risposta</summary>

**C.** Con tante colonne la distanza perde significato. Ridurre a poche dimensioni utili lo restituisce.

</details>

## Per approfondire

- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)
- [Visualizing K-Means Clustering, Naftali Harris](https://www.naftaliharris.com/blog/visualizing-k-means-clustering/)

---

[← 13. Alberi decisionali, random forest e gradient boosting](../13-gradient-boosting/README.it.md) &nbsp;·&nbsp; [15. Dividere i dati ed evitare il leakage →](../../03-evaluating-a-model-properly/15-data-splits-leakage/README.it.md)
