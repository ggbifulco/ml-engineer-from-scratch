[ML Engineer from scratch](../../../README.it.md) / [Modelli classici](../README.it.md)

# Alberi e gradient boosting

Un albero corregge l'altro: il metodo da battere sui dati tabellari.

[English](README.md) · Italiano &nbsp;|&nbsp; 85 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/07-gradient-boosting/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/gradient-boosting)

## Perché ti serve

La maggior parte dei dati aziendali sta in tabelle, con colonne miste, buchi e scale diverse. Qui il gradient boosting resta la prima scelta seria: non chiede di normalizzare, tollera i valori mancanti e trova da solo soglie e interazioni.

## Come funziona

Un **albero di decisione** divide i dati con domande a due vie ("reddito sotto 20.000?") scegliendo ogni volta quella che rende i due gruppi più omogenei. Da solo è instabile: con dati poco diversi esce un albero diverso.

Due modi per rimediare:
- **Random forest**: tanti alberi profondi su campioni casuali, poi la media.
- **Gradient boosting**: alberi piccoli in fila. Ognuno impara i **residui** lasciati dai precedenti, più precisamente il gradiente della loss, e contribuisce con un peso ridotto, il learning rate.

Il boosting quindi è discesa del gradiente, dove ogni passo è un albero invece di un aggiornamento di pesi.

## Costruiscilo

Albero e boosting scritti da zero, con early stopping su un insieme di validazione.

```python
import numpy as np
rng = np.random.default_rng(0)

class Tree:
    def __init__(self, depth=3, min_leaf=10): self.depth, self.min_leaf = depth, min_leaf

    def fit(self, X, y): self.root = self._grow(X, y, self.depth); return self

    def _grow(self, X, y, depth):
        best = (((y - y.mean()) ** 2).sum() - 1e-9, None, None)
        if depth > 0:
            for j in range(X.shape[1]):
                o = X[:, j].argsort(); xs, ys = X[o, j], y[o]
                n = len(y); k = np.arange(1, n)                       # left size for every split
                cs, cs2 = ys.cumsum(), (ys ** 2).cumsum()
                left = cs2[:-1] - cs[:-1] ** 2 / k                    # squared error in O(1) per split
                right = (cs2[-1] - cs2[:-1]) - (cs[-1] - cs[:-1]) ** 2 / (n - k)
                ok = (xs[1:] > xs[:-1]) & (k >= self.min_leaf) & (n - k >= self.min_leaf)
                if ok.any():
                    e = np.where(ok, left + right, np.inf); i = e.argmin()
                    if e[i] < best[0]: best = (e[i], j, (xs[i] + xs[i + 1]) / 2)
        if best[1] is None: return y.mean()
        _, j, t = best; m = X[:, j] <= t
        return j, t, self._grow(X[m], y[m], depth - 1), self._grow(X[~m], y[~m], depth - 1)

    def predict(self, X):
        def walk(node, idx, out):
            if not isinstance(node, tuple): out[idx] = node; return
            j, t, l, r = node; m = X[idx, j] <= t
            walk(l, idx[m], out); walk(r, idx[~m], out)
        out = np.empty(len(X)); walk(self.root, np.arange(len(X)), out); return out

def boost(X, y, Xv, yv, lr=0.1, max_trees=500, patience=20):
    base = y.mean(); trees = []; p, pv = np.full(len(y), base), np.full(len(yv), base)
    best, best_n = np.inf, 0
    for _ in range(max_trees):
        t = Tree().fit(X, y - p)                                      # learn what is still wrong
        trees.append(t); p += lr * t.predict(X); pv += lr * t.predict(Xv)
        err = ((yv - pv) ** 2).mean()
        if err < best: best, best_n = err, len(trees)
        elif len(trees) - best_n >= patience: break                   # early stopping
    trees = trees[:best_n]
    return lambda Z: base + lr * sum(t.predict(Z) for t in trees), best_n

X = rng.uniform(-3, 3, (3000, 5))                                     # only 3 of 5 features matter
y = np.sin(X[:, 0]) * 2 + (X[:, 1] > 0) * X[:, 2] + rng.normal(0, 0.3, 3000)
tr, va, te = slice(0, 2000), slice(2000, 2500), slice(2500, None)
rmse = lambda p: np.sqrt(((p - y[te]) ** 2).mean())

w = np.linalg.lstsq(np.c_[X[tr], np.ones(2000)], y[tr], rcond=None)[0]
model, n = boost(X[tr], y[tr], X[va], y[va])
print("linear      ", rmse(np.c_[X[te], np.ones(500)] @ w).round(3))
print("single tree ", rmse(Tree(depth=6).fit(X[tr], y[tr]).predict(X[te])).round(3))
print(f"boosting     {rmse(model(X[te])):.3f} with {n} trees   (noise floor 0.300)")
```

Eseguilo: `python learn.py run 7`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
linear       1.214
single tree  0.467
boosting     0.349 with 143 trees   (noise floor 0.300)
```

## In produzione

Usa LightGBM, XGBoost o CatBoost: sono la stessa idea con istogrammi, regolarizzazione e gestione delle categorie. Pochi parametri contano davvero: learning rate, foglie, minimo di esempi per foglia, campionamento di righe e colonne. Fissa il learning rate a 0,05, usa l'early stopping e cerca gli altri. Per spiegare le previsioni ci sono i valori SHAP: dicono cosa ha usato il modello, non cosa causa il fenomeno.

## Dove si rompe

- **Non estrapola.** Un albero restituisce medie viste in addestramento: su un trend in crescita prevede un tetto.
- **Identificativi come feature.** Con abbastanza valori diversi l'albero memorizza i clienti.
- **Early stopping sul test set.** Il numero di alberi è un iperparametro: sceglilo sulla validazione.

## Esercizio: La divisione al cuore di XGBoost

Le librerie di boosting moderne scelgono le divisioni con gradienti e Hessiane, e imparano da che parte mandare i valori **mancanti**. Implementa quella singola ricerca: è gran parte di ciò che le rende efficaci su tabelle disordinate.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 7
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Partecipa a una competizione tabellare conclusa su Kaggle con LightGBM. **È fatto quando** la differenza tra la tua validazione locale e il punteggio privato è piccola: è più importante della posizione in classifica.

## Controlla di aver capito

**1. In cosa random forest e boosting sono opposti?**

- **A.** Le foreste mediano alberi profondi indipendenti, il boosting somma alberi piccoli in sequenza
- **B.** Le foreste usano solo numeri
- **C.** Il boosting non può andare in overfitting

<details>
<summary>Risposta</summary>

**A.** Le prime riducono la varianza, il secondo riduce il bias un passo alla volta.

</details>

**2. Dimezzi il learning rate del boosting. Cosa devi cambiare?**

- **A.** Nulla
- **B.** Serve circa il doppio degli alberi
- **C.** Serve la metà degli alberi

<details>
<summary>Risposta</summary>

**B.** Passi più corti, più passi. Lascia decidere all'early stopping.

</details>

## Per approfondire

- [XGBoost: Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)

---

[← 6. Regressione logistica e soglie di decisione](../06-logistic-regression/README.it.md) &nbsp;·&nbsp; [8. Clustering e PCA senza etichette →](../08-clustering-pca/README.it.md)
