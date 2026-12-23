[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Regressione lineare fatta bene

Il modello più semplice, la regolarizzazione e cosa si impara guardando i residui.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/05-linear-regression/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/linear-regression)

## A cosa serve

È il primo modello da provare e spesso anche l'ultimo di cui hai bisogno. Si addestra in un istante, lo spieghi a chiunque e ti dà una baseline: se una rete da un milione di parametri lo batte dell'1%, sai quanto vale davvero tutta quella complessità.

## Come funziona

La predizione è una somma pesata: `ŷ = Xw + b`. Si cercano i pesi che rendono minimo l'errore quadratico medio. Una soluzione esatta esiste, sono i *minimi quadrati*, e dal punto di vista geometrico è la proiezione dei dati sullo spazio delle feature.

La **regolarizzazione** aggiunge una penalità ai pesi grandi. Ridge penalizza i quadrati e rende stabile la soluzione, lasso penalizza i valori assoluti e azzera quello che non serve.

I **residui** (`y - ŷ`) sono la parte da cui si impara di più: se hanno una forma riconoscibile, al modello è sfuggito qualcosa. Una curva fa pensare a una relazione non lineare, un ventaglio a un errore che cresce insieme al valore.

## Scriviamo il codice

Con due feature quasi uguali i pesi dei minimi quadrati diventano assurdi. Ridge li riporta a valori sensati, e guardando i residui si scopre un termine mancante: è proprio quello che dimezza l'errore.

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

Per eseguirlo: `python learn.py run 5`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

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

Nei tuoi report inserisci sempre due baseline: la media (o l'ultimo valore, se lavori con serie temporali) e la regressione lineare. Per grandezze che crescono in proporzione, come i prezzi, prova a predire il logaritmo. Se devi comunicare l'incertezza, con la quantile regression puoi stimare direttamente frasi del tipo "nel 90% dei casi sarà sotto X".

## Errori tipici

- **Scambiare i coefficienti per cause.** Gli ombrelli non fanno piovere. E se le feature sono correlate, anche il segno può ingannare.
- **Estrapolare.** Fuori dall'intervallo visto nel training la retta prosegue all'infinito, la realtà no.
- **Outlier.** Con l'errore al quadrato basta un solo valore assurdo per spostare tutto. Prova la Huber loss.

## Esercizio: Scegliere la penalità di ridge con un solo training

La validazione leave-one-out sembra richiedere `n` modelli diversi, ma con ridge ne basta uno. L'errore su ogni punto escluso è il suo residuo normale diviso per `1 - h`, dove `h` indica quanto quel punto attira la retta verso di sé. Usa questa formula per scegliere la penalità.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 5
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un dataset immobiliare pubblico e costruisci un modello lineare facendoti guidare solo dai residui: ogni feature che aggiungi deve nascere da un grafico. **Hai finito quando** migliori la versione iniziale di almeno il 20% e sai spiegare ogni passaggio.

## Mettiti alla prova

**1. Due feature quasi identiche producono coefficienti enormi e di segno opposto. Come rimedi?**

- **A.** Con la regolarizzazione ridge, oppure eliminandone una
- **B.** Aumentando le epoche
- **C.** Con una rete più profonda

<details>
<summary>Risposta</summary>

**A.** I dati non permettono di capire quale delle due conti: ridge sceglie la soluzione con i pesi più piccoli.

</details>

**2. In che cosa lasso è diverso da ridge?**

- **A.** È sempre più accurato
- **B.** Porta alcuni coefficienti esattamente a zero
- **C.** Non richiede di scalare i dati

<details>
<summary>Risposta</summary>

**B.** La penalità sul valore assoluto seleziona le feature.

</details>

## Per approfondire

- [An Introduction to Statistical Learning (free book)](https://www.statlearning.com/)
- [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html)

---

[← 4. Gradienti e autodiff da zero](../../01-hands-on-maths/04-gradients-autodiff/README.it.md) &nbsp;·&nbsp; [6. Regressione logistica e scelta della soglia →](../06-logistic-regression/README.it.md)
