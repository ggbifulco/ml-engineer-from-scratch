[ML Engineer from scratch](../../../README.it.md) / [Modelli classici](../README.it.md)

# Clustering e PCA senza etichette

Trovare struttura nei dati, e capire quando te la stai inventando.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/08-clustering-pca/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/clustering-pca)

## Perché ti serve

Spesso le etichette non esistono e la domanda è vaga: "che tipi di clienti abbiamo?". I metodi non supervisionati aiutano a esplorare, ma hanno un difetto pericoloso: danno sempre una risposta, anche quando non c'è nulla da trovare.

## Come funziona

**K-means** alterna due mosse: assegna ogni punto al centro più vicino, sposta ogni centro nella media dei suoi punti. Converge sempre, ma in un minimo locale: si riparte più volte e si tiene il risultato migliore.

**PCA** trova le direzioni di massima varianza. È la SVD dei dati centrati, e serve a comprimere, togliere rumore e visualizzare.

Per decidere se i gruppi sono reali:
- **Silhouette**: ogni punto è più vicino al proprio gruppo che al successivo?
- **Stabilità**: ripetendo su metà dei dati, escono gli stessi gruppi?
- **Utilità**: qualcuno farebbe qualcosa di diverso per ciascun gruppo?

## Costruiscilo

K-means con inizializzazione furba, silhouette e un test di stabilità, su dati con gruppi veri e su puro rumore.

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

Eseguilo: `python learn.py run 8`. Sulla CPU di un portatile stampa (i tempi cambiano):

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

Per testi e immagini: embedding, poi riduzione, poi clustering. HDBSCAN è spesso preferibile a k-means perché ammette forme irregolari e lascia fuori i punti isolati invece di forzarli in un gruppo. Dai ai gruppi nomi comprensibili leggendo dieci esempi per ciascuno. Se i gruppi alimentano un processo, fissa i centri: ricalcolarli ogni notte cambia le etichette a tutti.

## Dove si rompe

- **Interpretare le distanze in un grafico t-SNE o UMAP.** Dimensioni e distanze tra i gruppi sono in gran parte artefatti.
- **Alte dimensioni.** Le distanze tendono a somigliarsi tutte: riduci prima di raggruppare.
- **Gomito cercato a occhio.** Il grafico dell'inerzia scende sempre. Decidi con stabilità e utilità.

## Esercizio: Partenze migliori, varianza onesta

K-means dipende da dove comincia. Implementa l'inizializzazione k-means++, poi una PCA che impari media e direzioni solo dal training e applichi le stesse ai dati nuovi.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 8
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Raggruppa 1.000 recensioni o ticket reali per argomento. **È fatto quando** una persona esterna, leggendo cinque esempi per gruppo, assegna lo stesso nome che avevi dato tu in almeno tre quarti dei casi.

## Controlla di aver capito

**1. K-means su dati completamente casuali restituisce…**

- **A.** un errore
- **B.** comunque K gruppi
- **C.** un solo gruppo

<details>
<summary>Risposta</summary>

**B.** L'algoritmo divide sempre. Sta a te verificare che i gruppi siano stabili e utili.

</details>

**2. Perché standardizzare prima della PCA?**

- **A.** Per velocità
- **B.** Perché la PCA richiede dati positivi
- **C.** Perché una feature in unità grandi dominerebbe la varianza

<details>
<summary>Risposta</summary>

**C.** Il reddito in euro ha più varianza dell'età in anni solo per via dell'unità di misura.

</details>

## Per approfondire

- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)

---

[← 7. Alberi e gradient boosting](../07-gradient-boosting/README.it.md) &nbsp;·&nbsp; [9. Dividere i dati e fermare il leakage →](../../03-not-being-fooled/09-data-splits-leakage/README.it.md)
