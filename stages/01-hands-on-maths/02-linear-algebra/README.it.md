[ML Engineer from scratch](../../../README.it.md) / [Matematica con le mani](../README.it.md)

# Algebra lineare che si usa davvero

Matrici come trasformazioni, proiezioni e SVD: cosa conserva un modello e cosa butta via.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/01-hands-on-maths/02-linear-algebra/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/linear-algebra)

## Perché ti serve

Ogni layer lineare è una matrice, ogni embedding è un vettore, ogni ricerca semantica è un prodotto scalare. Non ti serve saper invertire matrici a mano. Ti serve capire a occhio cosa fa una matrice allo spazio: quali direzioni allunga, quali schiaccia, quali cancella.

## Come funziona

- **Prodotto scalare.** Misura quanto due vettori puntano nella stessa direzione, pesato per le loro lunghezze. Dividendo per le norme ottieni la similarità coseno.
- **Matrice per vettore.** Il risultato è una combinazione delle colonne della matrice. Le colonne sono il vocabolario, il vettore dice quanto usarne di ciascuna.
- **Rango.** Quante direzioni indipendenti sopravvivono alla trasformazione.
- **SVD.** Ogni matrice si scompone in rotazione, stiramento, rotazione: `M = U · S · Vᵀ`. I valori in `S` sono ordinati per importanza, quindi tenere i primi *k* dà la migliore approssimazione possibile di rango *k*.

## Costruiscilo

Costruiamo dati che sembrano a 50 dimensioni ma ne nascondono 3, e lasciamo che la SVD lo scopra.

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

Eseguilo: `python learn.py run 2`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
first singular values: [144.  124.9 103.2   1.2   1.2   1.1]
rank  1: error 0.748, numbers stored 350 of 15000
rank  2: error 0.477, numbers stored 700 of 15000
rank  3: error 0.027, numbers stored 1050 of 15000
rank 10: error 0.023, numbers stored 3500 of 15000
leftover is orthogonal: True
```

## In produzione

Il basso rango è ovunque: LoRA addestra due matrici sottili al posto di una enorme, la PCA comprime feature, i sistemi di raccomandazione fattorizzano la matrice utenti × prodotti. Per risolvere sistemi lineari usa `np.linalg.solve` o `lstsq`, mai l'inversa esplicita: è più lenta e numericamente peggiore.

## Dove si rompe

- **Coseno e prodotto scalare non sono intercambiabili.** Coincidono solo con vettori normalizzati. Se il tuo modello di embedding non normalizza, l'ordinamento cambia.
- **Matrici mal condizionate.** Se il rapporto tra il valore singolare massimo e il minimo è enorme, piccoli errori in ingresso esplodono in uscita. Due feature quasi identiche bastano a causarlo.
- **SVD senza centrare i dati.** La prima direzione finisce per descrivere la media, non la variazione.

## Esercizio: Trova la direzione principale moltiplicando

Non serve una decomposizione completa per trovare ciò che conta di più in una matrice: continua a moltiplicare e vince la direzione più forte. Implementa il metodo delle potenze, estrai le componenti una alla volta, poi scegli il rango in base all'energia da conservare.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 2
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Carica un'immagine in scala di grigi come matrice e ricostruiscila con rango 5, 20 e 80. **È fatto quando** hai un grafico errore contro numeri salvati e sai indicare il rango minimo a cui l'immagine resta riconoscibile.

## Controlla di aver capito

**1. Cosa indica un valore singolare vicino a zero?**

- **A.** Una direzione che la matrice quasi annulla
- **B.** Un errore di calcolo
- **C.** Che la matrice è simmetrica

<details>
<summary>Risposta</summary>

**A.** I valori singolari sono i fattori di stiramento lungo direzioni ortogonali: zero significa informazione persa.

</details>

**2. Una matrice 1000×1000 di rango 8 quanti numeri richiede se fattorizzata?**

- **A.** 1.000.000
- **B.** 8.000
- **C.** 16.000

<details>
<summary>Risposta</summary>

**C.** Due fattori 1000×8 e 8×1000: è esattamente l'idea su cui si basa LoRA.

</details>

## Per approfondire

- [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
- [Mathematics for Machine Learning (free book)](https://mml-book.github.io/)

---

[← 1. Pensare in vettori con NumPy](../01-numpy-vectors/README.it.md) &nbsp;·&nbsp; [3. Probabilità per chi addestra modelli →](../03-probability-for-ml/README.it.md)
