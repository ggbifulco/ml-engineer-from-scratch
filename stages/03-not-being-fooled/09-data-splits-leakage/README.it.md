[ML Engineer from scratch](../../../README.it.md) / [Non farsi ingannare](../README.it.md)

# Dividere i dati e fermare il leakage

Perché un modello perfetto in laboratorio fallisce il primo giorno.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/09-data-splits-leakage/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/data-splits-leakage)

## Perché ti serve

Il test set simula il futuro. Se dentro ci finisce un pezzo di passato, o se il training ha sbirciato, il numero che presenti è finzione. È l'errore più costoso del mestiere perché si presenta come un successo.

## Come funziona

Servono tre insiemi: **training** per imparare, **validazione** per scegliere, **test** per misurare una volta sola. La domanda che guida la divisione è: *cosa sarà nuovo quando il modello lavorerà davvero?*

- Nuovi utenti, pazienti, negozi → dividi per **gruppo**.
- Nuovi giorni → dividi per **tempo**: training prima, test dopo.
- Classi rare → divisione **stratificata**.

Le fughe più comuni: preprocessing stimato su tutto, duplicati quasi identici tra le due parti, feature che esistono solo **dopo** l'evento da prevedere. Se il risultato è troppo bello, cerca la fuga prima di festeggiare.

## Costruiscilo

Etichette **completamente casuali**: nessun modello onesto può superare il 50%. Guarda quanto è facile ottenere numeri splendidi sbagliando la procedura.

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

Eseguilo: `python learn.py run 9`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
split by row     100%   <- recognises the patient
split by patient 51%   <- the truth
features chosen outside the folds 84%   inside 50%
```

## In produzione

Metti ogni trasformazione dentro una pipeline, così viene stimata solo sul fold giusto. Per ogni feature annota **quando** diventa disponibile e confrontala con il momento della previsione. Salva gli elenchi degli identificativi di ciascun insieme insieme al modello. Conserva un ultimo test intatto e contane gli usi: dopo dieci sguardi è diventato validazione.

## Dove si rompe

- **La feature oracolo.** `data_chiusura_conto` predice benissimo l'abbandono: viene compilata quando il cliente è già andato via.
- **Duplicati.** Immagini ridimensionate o testi copiati finiscono in entrambe le parti. Cerca somiglianze, non solo uguaglianze.
- **Validazione incrociata casuale su serie temporali.** Il modello interpola tra ieri e domani.

## Esercizio: Divisioni che non barano

Due divisioni che ti serviranno sempre e che un mescolamento casuale sbaglia: per gruppo (lo stesso paziente mai da entrambe le parti) e per tempo, con un intervallo che elimina le righe di training la cui etichetta non era ancora nota.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 9
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un notebook pubblico con risultati eccellenti e cerca una fuga di informazione. **È fatto quando** ne trovi una e mostri il punteggio prima e dopo la correzione, oppure documenti i sei controlli che non hanno rivelato nulla.

## Controlla di aver capito

**1. Hai 10 radiografie per paziente. Come dividi?**

- **A.** Tutte le immagini di un paziente dalla stessa parte
- **B.** A caso per immagine
- **C.** Le prime 8 in training, le ultime 2 in test

<details>
<summary>Risposta</summary>

**A.** Altrimenti il modello riconosce il paziente, non la malattia.

</details>

**2. Normalizzi l'intero dataset e poi dividi. È un problema?**

- **A.** No, è solo una scala
- **B.** Solo con le reti neurali
- **C.** Sì: media e deviazione contengono informazioni del test

<details>
<summary>Risposta</summary>

**C.** Ogni trasformazione che impara dai dati va stimata solo sul training.

</details>

## Per approfondire

- [Leakage and the Reproducibility Crisis in ML-based Science](https://reproducible.cs.princeton.edu/)
- [scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

---

[← 8. Clustering e PCA senza etichette](../../02-classic-models/08-clustering-pca/README.it.md) &nbsp;·&nbsp; [10. Metriche che rispondono alla domanda giusta →](../10-classification-metrics/README.it.md)
