[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Clustering e PCA: lavorare senza etichette

Trovare una struttura nei dati e capire quando te la stai immaginando.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/08-clustering-pca/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/clustering-pca)

## A cosa serve

Spesso le etichette non ci sono e la domanda è vaga: "che tipi di clienti abbiamo?". I metodi non supervisionati aiutano a esplorare i dati, ma hanno un difetto pericoloso: una risposta la danno sempre, anche quando non c'è niente da trovare.

## Come funziona

**K-means** alterna due passaggi: assegna ogni punto al centroide più vicino, poi sposta ogni centroide nella media dei suoi punti. Converge sempre, ma in un minimo locale, quindi conviene lanciarlo più volte e tenere il risultato migliore.

La **PCA** trova le direzioni in cui i dati variano di più. In pratica è la SVD dei dati centrati, e serve per comprimere, togliere rumore e visualizzare.

Per capire se i cluster sono reali puoi controllare tre cose:
- **Silhouette**: ogni punto è più vicino al proprio cluster che a quello accanto?
- **Stabilità**: se ripeti su metà dei dati, escono gli stessi cluster?
- **Utilità**: qualcuno si comporterebbe in modo diverso con ciascun gruppo?

## Scriviamo il codice

Scriviamo k-means con un'inizializzazione intelligente, la silhouette e un test di stabilità, e li proviamo sia su dati con gruppi veri sia su puro rumore.

```python
import numpy as np
rng = np.random.default_rng(0)

def sqdist(A, B): return ((A[:, None] - B[None]) ** 2).sum(-1)

def kmeans(X, k, restarts=8, iters=50):
    best = (np.inf, None)
    for _ in range(restarts):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                                    # k-means++: spread the seeds
            d = sqdist(X, C).min(1)
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(iters):
            lab = sqdist(X, C).argmin(1)
            C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        inertia = sqdist(X, C).min(1).sum()
        if inertia < best[0]: best = (inertia, C)
    return best[1]

def silhouette(X, lab):
    D = np.sqrt(sqdist(X, X)); out = []
    for i in range(len(X)):
        same = lab == lab[i]
        if same.sum() < 2: continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == j].mean() for j in set(lab) if j != lab[i])
        out.append((b - a) / max(a, b))
    return np.mean(out)

def stability(X, k, rounds=5):
    """Cluster two random halves; do they agree on which pairs belong together?"""
    s = []
    for _ in range(rounds):
        p = rng.permutation(len(X)); h = len(X) // 2
        a, b = (sqdist(X, kmeans(X[i], k)).argmin(1) for i in (p[:h], p[h:]))
        A, B = a[:, None] == a, b[:, None] == b
        s.append((A & B).sum() / (A | B).sum())
    return np.mean(s)

centers = rng.normal(0, 6, (3, 10))
real = np.concatenate([c + rng.normal(size=(100, 10)) for c in centers])
noise = rng.normal(size=(300, 10))
for name, X in {"real groups": real, "pure noise": noise}.items():
    for k in (2, 3, 4):
        lab = sqdist(X, kmeans(X, k)).argmin(1)
        print(f"{name:11s} k={k}  silhouette {silhouette(X, lab):.2f}  stability {stability(X, k):.2f}")

Z = real - real.mean(0)
S = np.linalg.svd(Z, compute_uv=False)
print("variance explained by 2 components:", (S[:2] ** 2).sum().round(1) / (S ** 2).sum().round(1))
```

Per eseguirlo: `python learn.py run 8`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
real groups k=2  silhouette 0.62  stability 1.00
real groups k=3  silhouette 0.80  stability 1.00
real groups k=4  silhouette 0.57  stability 0.69
pure noise  k=2  silhouette 0.08  stability 0.36
pure noise  k=3  silhouette 0.08  stability 0.25
pure noise  k=4  silhouette 0.08  stability 0.20
variance explained by 2 components: 0.9629787706387882
```

## In produzione

Con testi e immagini si parte dagli embedding, si riducono le dimensioni e poi si fa il clustering. HDBSCAN è spesso preferibile a k-means, perché accetta forme irregolari e lascia fuori i punti isolati invece di infilarli per forza in un gruppo. Dai a ogni cluster un nome comprensibile, dopo aver letto una decina di esempi. Se i cluster alimentano un processo, blocca i centroidi: ricalcolandoli ogni notte cambieresti le etichette a tutti.

## Errori tipici

- **Interpretare le distanze in un grafico t-SNE o UMAP.** La dimensione dei gruppi e la distanza tra loro sono in gran parte artefatti del metodo.
- **Troppe dimensioni.** Le distanze tendono a diventare tutte simili: riduci le dimensioni prima di raggruppare.
- **Scegliere K a occhio con il metodo del gomito.** L'inerzia scende sempre. Decidi in base a stabilità e utilità.

## Esercizio: K-means++ e una PCA senza leakage

Il risultato di k-means dipende da dove si comincia. Implementa l'inizializzazione k-means++, poi scrivi una PCA che calcoli media e direzioni solo sul training set e applichi le stesse ai dati nuovi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 8
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Raggruppa per argomento 1.000 recensioni o ticket reali. **Hai finito quando** una persona esterna, leggendo cinque esempi per cluster, gli dà lo stesso nome che avevi scelto tu in almeno tre quarti dei casi.

## Mettiti alla prova

**1. Se lanci k-means su dati completamente casuali ottieni…**

- **A.** un errore
- **B.** comunque K cluster
- **C.** un solo cluster

<details>
<summary>Risposta</summary>

**B.** L'algoritmo divide sempre. Sta a te verificare che i cluster siano stabili e utili.

</details>

**2. Perché bisogna standardizzare i dati prima della PCA?**

- **A.** Per andare più veloci
- **B.** Perché la PCA richiede dati positivi
- **C.** Perché una feature con numeri grandi dominerebbe la varianza

<details>
<summary>Risposta</summary>

**C.** Il reddito in euro ha più varianza dell'età in anni solo per via dell'unità di misura.

</details>

## Per approfondire

- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)

---

[← 7. Alberi decisionali e gradient boosting](../07-gradient-boosting/README.it.md) &nbsp;·&nbsp; [9. Dividere i dati ed evitare il leakage →](../../03-not-being-fooled/09-data-splits-leakage/README.it.md)
