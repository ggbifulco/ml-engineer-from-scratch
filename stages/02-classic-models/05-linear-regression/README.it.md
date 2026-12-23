[ML Engineer from scratch](../../../README.it.md) / [Modelli classici](../README.it.md)

# Regressione lineare, sul serio

Il modello più semplice, la regolarizzazione e l'arte di leggere i residui.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/05-linear-regression/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/linear-regression)

## Perché ti serve

È il primo modello da provare e spesso l'ultimo di cui hai bisogno. Si addestra in un istante, si spiega a chiunque e ti dà un punto di riferimento: se una rete da un milione di parametri lo batte dell'1%, sai quanto vale davvero quella complessità.

## Come funziona

La previsione è una somma pesata: `ŷ = Xw + b`. Si cercano i pesi che minimizzano l'errore quadratico medio. Esiste una soluzione esatta, i *minimi quadrati*, che geometricamente è la proiezione dei dati sullo spazio delle feature.

La **regolarizzazione** aggiunge un costo ai pesi grandi. Ridge penalizza i quadrati e rende stabile la soluzione, lasso penalizza i valori assoluti e azzera ciò che non serve.

I **residui** (`y - ŷ`) sono la parte più istruttiva: se contengono una forma, il modello ha perso qualcosa. Una curva indica una relazione non lineare, un ventaglio un errore che cresce con il valore.

## Costruiscilo

Due feature quasi uguali rendono assurdi i pesi dei minimi quadrati. Ridge li rende di nuovo leggibili, e i residui rivelano un termine mancante: è quello a dimezzare l'errore.

```python
import numpy as np
rng = np.random.default_rng(0)

n = 200
size = rng.uniform(40, 160, n)                          # square metres
size_ft = size * 10.76 + rng.normal(0, 1, n)            # same thing in other units: collinear
age = rng.uniform(0, 60, n)
price = 2.0 * size - 0.05 * (age - 30) ** 2 + 80 + rng.normal(0, 8, n)

def fit(X, y, ridge=0.0):
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd                                   # same scale, or the penalty is unfair
    w = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: (Xn - mu) / sd @ w + y.mean(), w

X = np.c_[size, size_ft, age]
tr, te = np.arange(n) < 150, np.arange(n) >= 150
rmse = lambda f, X: np.sqrt(((f(X[te]) - price[te]) ** 2).mean())

for r in (0.0, 5.0):
    f, w = fit(X[tr], price[tr], r)
    print(f"ridge={r}: weights {w.round(1)}  test error {rmse(f, X):.1f}")
print("baseline (always the mean):", np.sqrt(((price[tr].mean() - price[te]) ** 2).mean()).round(1))

res = price[tr] - f(X[tr])                              # do residuals still depend on age?
for lo in (0, 20, 40):
    m = (age[tr] >= lo) & (age[tr] < lo + 20)
    print(f"age {lo}-{lo + 20}: mean residual {res[m].mean():+.1f}")

X2 = np.c_[size, age, age ** 2]                         # the pattern says: add a square term
f2, _ = fit(X2[tr], price[tr], 1.0)
print("with the square term:", rmse(f2, X2).round(1))
```

Eseguilo: `python learn.py run 5`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
ridge=0.0: weights [ 383.2 -310.2   -2.8]  test error 18.0
ridge=5.0: weights [35.9 35.8 -2.6]  test error 17.9
baseline (always the mean): 74.4
age 0-20: mean residual -8.7
age 20-40: mean residual +11.2
age 40-60: mean residual -6.0
with the square term: 9.7
```

## In produzione

Tieni sempre due riferimenti nel tuo report: la media (o l'ultimo valore, per le serie temporali) e la regressione lineare. Per grandezze che crescono in proporzione, come i prezzi, prova a prevedere il logaritmo. Se devi comunicare incertezza, la regressione quantile stima direttamente "nel 90% dei casi sarà sotto X".

## Dove si rompe

- **Coefficienti letti come cause.** Gli ombrelli non provocano la pioggia. Con feature correlate anche il segno può ingannare.
- **Estrapolare.** Fuori dall'intervallo visto in addestramento la retta prosegue all'infinito, la realtà no.
- **Outlier.** L'errore al quadrato dà a un singolo valore assurdo il potere di spostare tutto. Prova la loss di Huber.

## Esercizio: Scegliere ridge gratis

La validazione leave-one-out sembra richiedere `n` modelli. Per ridge ne basta uno: ogni errore escluso è il residuo normale diviso per `1 - h`, dove `h` dice quanto un punto tira la retta verso di sé. Usala per scegliere la penalità.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 5
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Su un dataset immobiliare pubblico costruisci un modello lineare guidato solo dai residui: ogni feature aggiunta deve nascere da un grafico. **È fatto quando** superi di almeno il 20% la versione iniziale e puoi raccontare ogni passaggio.

## Controlla di aver capito

**1. Due feature quasi identiche producono coefficienti enormi e di segno opposto. Rimedio?**

- **A.** Regolarizzazione ridge o rimuoverne una
- **B.** Più epoche
- **C.** Una rete più profonda

<details>
<summary>Risposta</summary>

**A.** I dati non sanno come dividere il merito: ridge preferisce la soluzione piccola.

</details>

**2. Lasso si distingue da ridge perché…**

- **A.** è sempre più accurata
- **B.** porta alcuni coefficienti esattamente a zero
- **C.** non richiede scalatura

<details>
<summary>Risposta</summary>

**B.** La penalità in valore assoluto seleziona le feature.

</details>

## Per approfondire

- [An Introduction to Statistical Learning (free book)](https://www.statlearning.com/)
- [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html)

---

[← 4. Gradienti e autodiff da zero](../../01-hands-on-maths/04-gradients-autodiff/README.it.md) &nbsp;·&nbsp; [6. Regressione logistica e soglie di decisione →](../06-logistic-regression/README.it.md)
