[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Alberi decisionali e gradient boosting

Ogni albero corregge gli errori dei precedenti: è il metodo da battere sui dati tabellari.

[English](README.md) · Italiano &nbsp;|&nbsp; 85 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/07-gradient-boosting/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/gradient-boosting)

## A cosa serve

La maggior parte dei dati aziendali sta in tabelle, con colonne di tipo diverso, valori mancanti e scale che non c'entrano niente l'una con l'altra. Qui il gradient boosting resta la prima scelta: non richiede di normalizzare, gestisce i valori mancanti e trova da solo soglie e interazioni.

## Come funziona

Un **albero decisionale** divide i dati con domande a due risposte ("reddito sotto 20.000?") e sceglie ogni volta quella che rende i due gruppi più omogenei. Da solo è instabile: basta cambiare di poco i dati per ottenere un albero diverso.

Ci sono due modi per rimediare:
- **Random forest**: tanti alberi profondi, ognuno su un campione casuale, e poi la media.
- **Gradient boosting**: tanti alberi piccoli, uno dopo l'altro. Ognuno impara i **residui** lasciati dai precedenti (per la precisione, il gradiente della loss) e contribuisce con un peso ridotto, il learning rate.

Il boosting, in altre parole, è una gradient descent in cui ogni passo è un albero invece di un aggiornamento dei pesi.

## Scriviamo il codice

Scriviamo da zero sia l'albero sia il boosting, con early stopping sul validation set.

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

Per eseguirlo: `python learn.py run 7`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
linear       1.214
single tree  0.467
boosting     0.349 with 143 trees   (noise floor 0.300)
```

## In produzione

Usa LightGBM, XGBoost o CatBoost: l'idea è la stessa, con in più istogrammi, regolarizzazione e gestione delle variabili categoriche. I parametri che contano davvero sono pochi: learning rate, numero di foglie, minimo di esempi per foglia, campionamento di righe e colonne. Fissa il learning rate a 0,05, usa l'early stopping e cerca gli altri. Per spiegare le predizioni ci sono i valori SHAP, che però dicono che cosa ha usato il modello, non che cosa causa il fenomeno.

## Errori tipici

- **Non sa estrapolare.** Un albero restituisce medie di valori visti nel training: se il trend è in crescita, a un certo punto si ferma.
- **ID usati come feature.** Se i valori diversi sono tanti, l'albero impara a memoria i clienti.
- **Early stopping sul test set.** Il numero di alberi è un iperparametro, quindi va scelto sul validation set.

## Esercizio: Lo split alla base di XGBoost

Le librerie di boosting moderne scelgono gli split usando gradienti ed hessiane, e imparano da che parte mandare i valori **mancanti**. Implementa questa ricerca: è gran parte del motivo per cui funzionano così bene su tabelle disordinate.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 7
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Partecipa con LightGBM a una competizione Kaggle già conclusa su dati tabellari. **Hai finito quando** la differenza tra la tua validation locale e il punteggio privato è piccola: conta più della posizione in classifica.

## Mettiti alla prova

**1. In che cosa random forest e boosting sono opposti?**

- **A.** Le random forest fanno la media di alberi profondi e indipendenti, il boosting somma alberi piccoli in sequenza
- **B.** Le random forest usano solo numeri
- **C.** Il boosting non può andare in overfitting

<details>
<summary>Risposta</summary>

**A.** Le prime riducono la varianza, il secondo riduce il bias un passo alla volta.

</details>

**2. Dimezzi il learning rate del boosting. Che cosa devi cambiare?**

- **A.** Niente
- **B.** Serve circa il doppio degli alberi
- **C.** Serve la metà degli alberi

<details>
<summary>Risposta</summary>

**B.** Se i passi sono più corti ne servono di più. Lascia decidere all'early stopping.

</details>

## Per approfondire

- [XGBoost: Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)

---

[← 6. Regressione logistica e scelta della soglia](../06-logistic-regression/README.it.md) &nbsp;·&nbsp; [8. Clustering e PCA: lavorare senza etichette →](../08-clustering-pca/README.it.md)
