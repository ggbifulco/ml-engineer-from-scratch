[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Dividere i dati ed evitare il leakage

Perché un modello perfetto in laboratorio può fallire il primo giorno.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/09-data-splits-leakage/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/data-splits-leakage)

## A cosa serve

Il test set serve a simulare il futuro. Se dentro ci finiscono dati già visti, o se nel training è entrato qualcosa del test, il numero che presenti non vale niente. È l'errore più costoso di questo lavoro, perché ha l'aspetto di un successo.

## Come funziona

Servono tre insiemi: **training** per imparare, **validation** per scegliere, **test** per misurare una volta sola. Per decidere come dividerli chiediti: *che cosa sarà nuovo quando il modello lavorerà davvero?*

- Nuovi utenti, pazienti o negozi → dividi per **gruppo**.
- Nuovi giorni → dividi per **tempo**, con il training prima e il test dopo.
- Classi rare → usa uno split **stratificato**.

I casi di leakage più comuni sono tre: il preprocessing stimato su tutti i dati, i duplicati quasi identici finiti in entrambe le parti e le feature che esistono solo **dopo** l'evento da predire. Se il risultato è troppo bello, cerca il leakage prima di festeggiare.

## Scriviamo il codice

Usiamo etichette **completamente casuali**, su cui nessun modello onesto può superare il 50%. Guarda quanto è facile ottenere numeri splendidi sbagliando procedura.

```python
import numpy as np
rng = np.random.default_rng(0)

def knn_acc(Xtr, ytr, Xte, yte):
    d = ((Xte[:, None] - Xtr[None]) ** 2).sum(-1)
    return (ytr[d.argmin(1)] == yte).mean()

# Leak 1: several rows per patient, random split
patients = np.repeat(np.arange(60), 10)
style = rng.normal(size=(60, 20))                       # each patient has a recognisable "style"
X = style[patients] + 0.3 * rng.normal(size=(600, 20))
y = rng.integers(0, 2, 60)[patients]                    # diagnosis: a coin flip per patient
rows = rng.permutation(600)
by_row = knn_acc(X[rows[:450]], y[rows[:450]], X[rows[450:]], y[rows[450:]])
accs = []
for _ in range(20):
    test_p = rng.choice(60, 15, replace=False); m = np.isin(patients, test_p)
    accs.append(knn_acc(X[~m], y[~m], X[m], y[m]))
print(f"split by row     {by_row:.0%}   <- recognises the patient")
print(f"split by patient {np.mean(accs):.0%}   <- the truth")

# Leak 2: choosing features on ALL the data before cross-validation
def top(X, y, k=20):                                    # features most correlated with the label
    return np.abs((X - X.mean(0)).T @ (y - y.mean())).argsort()[-k:]
def cv(select_inside):
    X, y = rng.normal(size=(80, 5000)), rng.integers(0, 2, 80)
    folds, accs, all_f = np.array_split(rng.permutation(80), 8), [], top(X, y)
    for f in folds:
        tr = np.setdiff1d(np.arange(80), f)
        cols = top(X[tr], y[tr]) if select_inside else all_f
        accs.append(knn_acc(X[np.ix_(tr, cols)], y[tr], X[np.ix_(f, cols)], y[f]))
    return np.mean(accs)
outside, inside = (np.mean([cv(s) for _ in range(20)]) for s in (False, True))
print(f"features chosen outside the folds {outside:.0%}   inside {inside:.0%}")
```

Per eseguirlo: `python learn.py run 9`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
split by row     100%   <- recognises the patient
split by patient 51%   <- the truth
features chosen outside the folds 84%   inside 50%
```

## In produzione

Metti ogni trasformazione dentro una pipeline, così viene stimata solo sul fold giusto. Per ogni feature annota **quando** diventa disponibile e confronta quella data con il momento della predizione. Insieme al modello salva l'elenco degli ID di ciascun insieme. Tieni da parte un ultimo test set e conta quante volte lo usi: dopo dieci sguardi è diventato un validation set.

## Errori tipici

- **La feature che sa già la risposta.** `data_chiusura_conto` predice benissimo l'abbandono, ma viene compilata quando il cliente se n'è già andato.
- **Duplicati.** Immagini ridimensionate e testi copiati finiscono da entrambe le parti. Cerca le somiglianze, non solo le copie identiche.
- **Cross-validation casuale sulle serie temporali.** Il modello non deve fare altro che interpolare tra ieri e domani.

## Esercizio: Split senza leakage

Scrivi i due split che ti serviranno sempre e che un semplice shuffle sbaglia. Il primo è per gruppo, così lo stesso paziente non finisce mai da entrambe le parti. Il secondo è per tempo e lascia un intervallo, per scartare le righe di training la cui etichetta non era ancora nota.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 9
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un notebook pubblico con risultati eccellenti e cerca un caso di leakage. **Hai finito quando** ne trovi uno e mostri il punteggio prima e dopo la correzione, oppure quando hai documentato sei controlli che non hanno trovato nulla.

## Mettiti alla prova

**1. Hai 10 radiografie per paziente. Come dividi i dati?**

- **A.** Tutte le immagini di un paziente dalla stessa parte
- **B.** A caso, immagine per immagine
- **C.** Le prime 8 in training, le ultime 2 in test

<details>
<summary>Risposta</summary>

**A.** Altrimenti il modello impara a riconoscere il paziente, non la malattia.

</details>

**2. Normalizzi tutto il dataset e poi lo dividi. È un problema?**

- **A.** No, è solo un cambio di scala
- **B.** Solo con le reti neurali
- **C.** Sì: media e deviazione standard contengono informazioni del test set

<details>
<summary>Risposta</summary>

**C.** Ogni trasformazione che impara qualcosa dai dati va stimata solo sul training set.

</details>

## Per approfondire

- [Leakage and the Reproducibility Crisis in ML-based Science](https://reproducible.cs.princeton.edu/)
- [scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

---

[← 8. Clustering e PCA: lavorare senza etichette](../../02-classic-models/08-clustering-pca/README.it.md) &nbsp;·&nbsp; [10. Scegliere la metrica giusta →](../10-classification-metrics/README.it.md)
