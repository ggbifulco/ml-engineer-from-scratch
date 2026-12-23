[ML Engineer from scratch](../../../README.it.md) / [La matematica che serve](../README.it.md)

# L'algebra lineare che si usa davvero

Matrici come trasformazioni, proiezioni e SVD: che cosa conserva un modello e che cosa butta via.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/02-linear-algebra/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/linear-algebra)

## A cosa serve

Ogni layer lineare è una matrice, ogni embedding è un vettore, ogni ricerca semantica è un prodotto scalare. Non devi saper invertire le matrici a mano: devi capire a colpo d'occhio che cosa fa una matrice allo spazio, cioè quali direzioni allunga, quali schiaccia e quali elimina.

## Come funziona

- **Prodotto scalare.** Misura quanto due vettori puntano nella stessa direzione, tenendo conto anche della loro lunghezza. Se dividi per le norme ottieni la cosine similarity.
- **Matrice per vettore.** Il risultato è una combinazione delle colonne della matrice: il vettore dice quanto prendere di ognuna.
- **Rango.** È il numero di direzioni indipendenti che sopravvivono alla trasformazione.
- **SVD.** Ogni matrice si può scomporre in una rotazione, un allungamento e un'altra rotazione: `M = U · S · Vᵀ`. I valori in `S` sono in ordine di importanza, quindi tenendo i primi *k* ottieni la migliore approssimazione possibile di rango *k*.

## Scriviamo il codice

Creiamo dei dati che sembrano avere 50 dimensioni ma in realtà ne hanno 3, e lasciamo che sia la SVD a scoprirlo.

```python
import numpy as np
rng = np.random.default_rng(1)

latent = rng.normal(size=(300, 3))              # the 3 real causes
mixing = rng.normal(size=(3, 50))               # spread over 50 sensors
X = latent @ mixing + 0.05 * rng.normal(size=(300, 50))

U, S, Vt = np.linalg.svd(X, full_matrices=False)
print("first singular values:", S[:6].round(1))  # a cliff after the third

def low_rank(k):
    return (U[:, :k] * S[:k]) @ Vt[:k]

for k in (1, 2, 3, 10):
    err = np.linalg.norm(X - low_rank(k)) / np.linalg.norm(X)
    stored = k * (U.shape[0] + Vt.shape[1])
    print(f"rank {k:2d}: error {err:.3f}, numbers stored {stored} of {X.size}")

# Projection: the component of v along a direction, and what is left
v, d = X[0], Vt[0]
along = (v @ d) * d
print("leftover is orthogonal:", np.isclose((v - along) @ d, 0))
```

Per eseguirlo: `python learn.py run 2`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
first singular values: [144.  124.9 103.2   1.2   1.2   1.1]
rank  1: error 0.748, numbers stored 350 of 15000
rank  2: error 0.477, numbers stored 700 of 15000
rank  3: error 0.027, numbers stored 1050 of 15000
rank 10: error 0.023, numbers stored 3500 of 15000
leftover is orthogonal: True
```

## In produzione

Il rango basso è ovunque: LoRA addestra due matrici strette al posto di una enorme, la PCA comprime le feature, i sistemi di raccomandazione fattorizzano la matrice utenti × prodotti. Per risolvere un sistema lineare usa `np.linalg.solve` o `lstsq` e non calcolare mai l'inversa: è più lenta e numericamente meno precisa.

## Errori tipici

- **Coseno e prodotto scalare non sono intercambiabili.** Danno lo stesso risultato solo se i vettori sono normalizzati. Se il tuo modello di embedding non li normalizza, l'ordine dei risultati cambia.
- **Matrici mal condizionate.** Quando il valore singolare più grande è enormemente maggiore del più piccolo, un piccolo errore in input diventa enorme in output. Bastano due feature quasi identiche.
- **SVD su dati non centrati.** La prima direzione finisce per descrivere la media invece della variabilità.

## Esercizio: Trovare la direzione principale con le moltiplicazioni

Per trovare la direzione più importante di una matrice non serve una decomposizione completa: basta continuare a moltiplicare, e alla fine prevale la più forte. Implementa il metodo delle potenze, estrai le componenti una alla volta e scegli il rango in base all'energia che vuoi conservare.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 2
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Carica un'immagine in scala di grigi come matrice e ricostruiscila con rango 5, 20 e 80. **Hai finito quando** hai un grafico che mette a confronto l'errore e la quantità di numeri salvati, e sai dire qual è il rango minimo con cui l'immagine è ancora riconoscibile.

## Mettiti alla prova

**1. Che cosa indica un valore singolare vicino a zero?**

- **A.** Una direzione che la matrice quasi annulla
- **B.** Un errore di calcolo
- **C.** Che la matrice è simmetrica

<details>
<summary>Risposta</summary>

**A.** I valori singolari dicono quanto la matrice allunga lo spazio lungo direzioni ortogonali: zero vuol dire informazione persa.

</details>

**2. Quanti numeri servono per memorizzare una matrice 1000×1000 di rango 8 fattorizzata?**

- **A.** 1.000.000
- **B.** 8.000
- **C.** 16.000

<details>
<summary>Risposta</summary>

**C.** Bastano due fattori, 1000×8 e 8×1000: è esattamente l'idea su cui si basa LoRA.

</details>

## Per approfondire

- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
- [Mathematics for Machine Learning (free book)](https://mml-book.github.io/)

---

[← 1. NumPy: ragionare per vettori](../01-numpy-vectors/README.it.md) &nbsp;·&nbsp; [3. La probabilità che serve nel machine learning →](../03-probability-for-ml/README.it.md)
