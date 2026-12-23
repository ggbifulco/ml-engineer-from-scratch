[ML Engineer from scratch](../../../README.it.md) / [Modelli classici](../README.it.md)

# Regressione logistica e soglie di decisione

Dalla probabilità all'azione: la soglia è una scelta di costo, non 0,5.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/06-logistic-regression/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/logistic-regression)

## Perché ti serve

Moltissime decisioni aziendali sono un sì o un no: approvare, bloccare, richiamare. La regressione logistica dà una probabilità, è veloce, spiegabile e ancora oggi difficile da battere quando le feature sono buone. Ma il modello non decide: decide la soglia, e quella tocca a te.

## Come funziona

Si calcola una somma pesata come nella regressione lineare, poi la **sigmoide** `1 / (1 + e^-z)` la comprime tra 0 e 1. La somma pesata ha un significato preciso: è il logaritmo delle quote. La loss è la cross-entropy, che qui è convessa: un solo minimo, nessun dramma di inizializzazione.

Per la **soglia**, confronta i costi. Se bloccare un cliente onesto costa `FP` e lasciar passare una frode costa `FN`, agisci quando `p > FP / (FP + FN)`. La formula vale se le probabilità sono calibrate; altrimenti cerca la soglia che minimizza il costo su dati di validazione.

## Costruiscilo

Un rilevatore di frodi addestrato da zero, con la soglia scelta in euro.

```python
import numpy as np
rng = np.random.default_rng(0)

def make(n):
    X = np.c_[rng.normal(size=n), rng.normal(size=n), rng.integers(0, 2, n)]  # amount, hour, new device
    logit = -3.5 + 1.2 * X[:, 0] + 0.1 * X[:, 1] + 1.8 * X[:, 2]
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)

sigmoid = lambda z: 1 / (1 + np.exp(-z))

def train(X, y, lr=0.5, steps=2000, l2=1e-3):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        g = sigmoid(X @ w + b) - y                 # the whole gradient of cross-entropy
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b

Xtr, ytr = make(8000); Xva, yva = make(4000); Xte, yte = make(4000)
w, b = train(Xtr, ytr)
print("odds multipliers:", np.exp(w).round(2), "(amount, hour, new device)")

COST_FP, COST_FN = 5, 100                          # annoyed customer vs. unpaid fraud
def cost(p, y, t):
    act = p >= t
    return (act & (y == 0)).sum() * COST_FP + (~act & (y == 1)).sum() * COST_FN

pva, pte = sigmoid(Xva @ w + b), sigmoid(Xte @ w + b)
grid = np.linspace(0.01, 0.9, 90)
best = grid[np.argmin([cost(pva, yva, t) for t in grid])]    # chosen on validation
print(f"theory {COST_FP / (COST_FP + COST_FN):.3f}, best on validation {best:.3f}")
for t in (0.5, best):
    print(f"threshold {t:.2f}: accuracy {((pte >= t) == yte).mean():.1%}, cost on test {cost(pte, yte, t)}")
```

La soglia 0,5 ha l'accuratezza più alta e il costo peggiore. È l'esempio più concreto del perché l'accuratezza non è l'obiettivo.

Eseguilo: `python learn.py run 6`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
odds multipliers: [3.21 1.08 5.26] (amount, hour, new device)
theory 0.048, best on validation 0.050
threshold 0.50: accuracy 88.8%, cost on test 40440
threshold 0.05: accuracy 51.6%, cost on test 12440
```

## In produzione

Spesso due soglie funzionano meglio di una: sotto la prima si approva, sopra la seconda si blocca, nel mezzo decide una persona. La fascia centrale si dimensiona su quante pratiche il team riesce a vedere ogni giorno. Rivedi i costi con chi conosce il business ogni trimestre: cambiano più spesso del modello.

## Dove si rompe

- **Ricampionare le classi e poi usare le probabilità.** Dopo un sovracampionamento le probabilità sono gonfiate. Meglio spostare la soglia.
- **Separazione perfetta.** Se una feature divide esattamente le classi i pesi crescono all'infinito: di solito è una fuga di informazione dal futuro.
- **Relazioni a U.** Il modello è lineare nei logit: un rischio alto sia per i giovanissimi sia per gli anziani richiede di trasformare l'età.

## Esercizio: Dalle probabilità alle decisioni

Addestra il modello con il metodo di Newton, che richiede pochi passi invece di migliaia, poi trasforma le probabilità nella decisione meno costosa. Con probabilità calibrate la soglia migliore ha una formula: non serve cercarla.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 6
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Scegli un problema sì/no che conosci e fai stimare i costi dei due errori a tre persone. **È fatto quando** mostri come cambia la soglia con le tre stime e quanto costerebbe restare a 0,5.

## Controlla di aver capito

**1. Un falso negativo costa 9 volte un falso positivo. Con probabilità calibrate, la soglia ottimale è…**

- **A.** 0,9
- **B.** 0,5
- **C.** 0,1

<details>
<summary>Risposta</summary>

**C.** Soglia = costo_FP / (costo_FP + costo_FN) = 1 / 10.

</details>

**2. Un coefficiente di 0,7 significa che aumentando la feature di 1…**

- **A.** la probabilità sale di 0,7
- **B.** le quote (odds) si moltiplicano per circa 2
- **C.** la classe cambia

<details>
<summary>Risposta</summary>

**B.** exp(0,7) ≈ 2. L'effetto sulla probabilità dipende dal punto di partenza.

</details>

## Per approfondire

- [scikit-learn: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Google: Classification crash course](https://developers.google.com/machine-learning/crash-course/classification)

---

[← 5. Regressione lineare, sul serio](../05-linear-regression/README.it.md) &nbsp;·&nbsp; [7. Alberi e gradient boosting →](../07-gradient-boosting/README.it.md)
