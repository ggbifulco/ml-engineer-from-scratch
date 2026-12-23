[ML Engineer from scratch](../../../README.it.md) / [Machine learning classico](../README.it.md)

# Regressione logistica e scelta della soglia

Dalla probabilità alla decisione: la soglia dipende dai costi, non è sempre 0,5.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-models/06-logistic-regression/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/logistic-regression)

## A cosa serve

Tantissime decisioni aziendali sono un sì o un no: approvare, bloccare, richiamare. La regressione logistica restituisce una probabilità, è veloce, si spiega facilmente e, con buone feature, è ancora oggi difficile da battere. Ma a decidere non è il modello: è la soglia, e quella la scegli tu.

## Come funziona

Si calcola una somma pesata, come nella regressione lineare, e poi la **sigmoide** `1 / (1 + e^-z)` la porta tra 0 e 1. La somma pesata ha un significato preciso: è il logaritmo degli odds. La loss è la cross-entropy, che in questo caso è convessa: il minimo è uno solo e l'inizializzazione non è un problema.

Per scegliere la **soglia** si confrontano i costi. Se bloccare un cliente onesto costa `FP` e lasciar passare una frode costa `FN`, conviene agire quando `p > FP / (FP + FN)`. La formula vale solo se le probabilità sono calibrate; altrimenti cerca sul validation set la soglia che riduce al minimo il costo.

## Scriviamo il codice

Costruiamo da zero un modello antifrode e scegliamo la soglia ragionando in euro.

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

Con la soglia a 0,5 l'accuracy è la più alta e il costo il peggiore. Difficile trovare un esempio più chiaro del perché l'accuracy non è l'obiettivo.

Per eseguirlo: `python learn.py run 6`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
odds multipliers: [3.21 1.08 5.26] (amount, hour, new device)
theory 0.048, best on validation 0.050
threshold 0.50: accuracy 88.8%, cost on test 40440
threshold 0.05: accuracy 51.6%, cost on test 12440
```

## In produzione

Spesso due soglie funzionano meglio di una: sotto la prima si approva, sopra la seconda si blocca, e nel mezzo decide una persona. La fascia centrale va dimensionata in base a quante pratiche il team riesce a esaminare ogni giorno. Rivedi i costi ogni trimestre con chi conosce il business, perché cambiano più spesso del modello.

## Errori tipici

- **Fare resampling delle classi e poi usare le probabilità.** Dopo un oversampling le probabilità sono gonfiate. Meglio spostare la soglia.
- **Separazione perfetta.** Se una feature divide esattamente le classi, i pesi crescono all'infinito. Di solito è un caso di leakage: stai usando un'informazione che arriva dal futuro.
- **Relazioni a U.** Il modello è lineare nei logit. Se il rischio è alto sia per i giovanissimi sia per gli anziani, l'età va trasformata.

## Esercizio: Dalle probabilità alle decisioni

Addestra il modello con il metodo di Newton, che converge in pochi passi invece che in migliaia, poi usa le probabilità per prendere la decisione meno costosa. Se sono calibrate, la soglia migliore si ricava con una formula e non serve cercarla.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 6
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Scegli un problema sì/no che conosci e chiedi a tre persone di stimare il costo dei due tipi di errore. **Hai finito quando** sai mostrare come cambia la soglia con le tre stime e quanto costerebbe restare a 0,5.

## Mettiti alla prova

**1. Un falso negativo costa 9 volte un falso positivo. Se le probabilità sono calibrate, la soglia ottimale è…**

- **A.** 0,9
- **B.** 0,5
- **C.** 0,1

<details>
<summary>Risposta</summary>

**C.** Soglia = costo_FP / (costo_FP + costo_FN) = 1 / 10.

</details>

**2. Un coefficiente di 0,7 significa che, se la feature aumenta di 1…**

- **A.** la probabilità sale di 0,7
- **B.** gli odds si moltiplicano circa per 2
- **C.** la classe cambia

<details>
<summary>Risposta</summary>

**B.** exp(0,7) ≈ 2. L'effetto sulla probabilità dipende dal valore di partenza.

</details>

## Per approfondire

- [scikit-learn: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Google: Classification crash course](https://developers.google.com/machine-learning/crash-course/classification)

---

[← 5. Regressione lineare fatta bene](../05-linear-regression/README.it.md) &nbsp;·&nbsp; [7. Alberi decisionali e gradient boosting →](../07-gradient-boosting/README.it.md)
