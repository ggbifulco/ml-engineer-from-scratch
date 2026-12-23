[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Feature engineering: costruire feature utili

Categorie, date, aggregati e target encoding, senza introdurre leakage.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/12-feature-engineering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/feature-engineering)

## A cosa serve

Sui dati tabellari una feature azzeccata vale più di cento prove sugli iperparametri. "Importo" dice poco, "importo diviso per la spesa media del cliente" dice quasi tutto. È con le feature che la conoscenza del dominio entra nel modello.

## Come funziona

Ecco le trasformazioni che di solito rendono di più:

- **Rapporti e differenze** rispetto a un riferimento: il cliente, la categoria, il mese precedente.
- **Aggregati nel tempo**: conteggi e medie degli ultimi 7 e 30 giorni, calcolati solo sul passato.
- **Variabili cicliche**: ora e mese si rappresentano su un cerchio, con seno e coseno.
- **Categorie**: one-hot encoding se sono poche, **target encoding** se sono tante. Quest'ultimo sostituisce la categoria con la media del target, ma va calcolato solo **out-of-fold** e avvicinato alla media globale quando gli esempi sono pochi.
- **Valori mancanti**: spesso il fatto che un dato manchi è già un'informazione. Aggiungi una colonna che lo segnali.

## Scriviamo il codice

Facciamo il target encoding prima nel modo sbagliato e poi in quello giusto, su categorie che **non hanno alcun effetto** sul target.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

n = 6000
df = pd.DataFrame({"shop": rng.integers(0, 2000, n), "y": rng.integers(0, 2, n)})   # pure noise
train, test = df[:4000].copy(), df[4000:].copy()

def encode(keys, y, on, smooth):
    prior, g = y.mean(), y.groupby(keys).agg(["sum", "count"])
    table = (g["sum"] + smooth * prior) / (g["count"] + smooth)     # few examples: stay near the prior
    return on.map(table).fillna(prior)                             # unseen category: the prior

def out_of_fold(d, smooth=20, k=5):
    out, fold = pd.Series(index=d.index, dtype=float), rng.integers(0, k, len(d))
    for f in range(k):
        rest = d[fold != f]
        out[fold == f] = encode(rest["shop"], rest["y"], d["shop"][fold == f], smooth)
    return out

corr = lambda a, b: np.corrcoef(a, b)[0, 1]
naive_tr = encode(train["shop"], train["y"], train["shop"], 0)
naive_te = encode(train["shop"], train["y"], test["shop"], 0)
print(f"naive      : correlation in training {corr(naive_tr, train['y']):+.2f}, on new data {corr(naive_te, test['y']):+.2f}")
print(f"out of fold: correlation in training {corr(out_of_fold(train), train['y']):+.2f}")

# Point-in-time aggregate: only the past, never the current row
tx = pd.DataFrame({"user": [1, 1, 1, 2, 2], "day": pd.to_datetime(
    ["2026-01-01", "2026-01-05", "2026-01-20", "2026-01-02", "2026-01-03"]), "amount": [10, 30, 200, 5, 7.]})
tx = tx.sort_values(["user", "day"])
past = tx.set_index("day").groupby("user")["amount"].rolling("30D", closed="left").mean()
tx["usual"] = past.to_numpy()
tx["ratio"] = tx["amount"] / tx["usual"]
print(tx)

hour = np.array([23, 0, 12]); circle = np.c_[np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
print("distance 23h-0h %.2f, 23h-12h %.2f" % (np.linalg.norm(circle[0] - circle[1]), np.linalg.norm(circle[0] - circle[2])))
```

Per eseguirlo: `python learn.py run 12`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
naive      : correlation in training +0.67, on new data -0.02
out of fold: correlation in training +0.03
   user        day  amount  usual  ratio
0     1 2026-01-01    10.0    NaN    NaN
1     1 2026-01-05    30.0   10.0    3.0
2     1 2026-01-20   200.0   20.0   10.0
3     2 2026-01-02     5.0    NaN    NaN
4     2 2026-01-03     7.0    5.0    1.4
distance 23h-0h 0.26, 23h-12h 1.98
```

## In produzione

Ogni feature è codice da mantenere. Aggiungila solo se migliora la validation in modo netto, e ogni tanto prova a toglierne qualcuna. Tieni un catalogo con definizione, fonte, momento in cui il dato è disponibile e responsabile. La parte difficile non è calcolare la feature nel notebook, ma calcolarla in modo **identico** al momento della predizione.

## Errori tipici

- **Finestre che includono il presente.** Una media degli "ultimi 30 giorni" che contiene anche la transazione da valutare è leakage.
- **Categorie nuove in produzione.** Un negozio aperto ieri non ha ancora una codifica: prevedi un valore di default.
- **Prendere alla lettera la feature importance.** Quella calcolata dagli alberi favorisce le colonne con molti valori diversi. Meglio la permutation importance sul validation set.

## Esercizio: Feature calcolate solo con i dati di allora

Molti risultati eccellenti offline crollano in produzione per questo motivo: una feature è stata calcolata con dati arrivati dopo. Scrivi un join point-in-time e un aggregato su finestra mobile che non guardino mai al futuro.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 12
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Su un dataset di transazioni crea dieci feature, scrivendo prima l'ipotesi che sta dietro a ognuna. **Hai finito quando** sai dire quali ipotesi hanno retto e il modello finale ne usa al massimo cinque.

## Mettiti alla prova

**1. Perché si codifica l'ora del giorno con seno e coseno?**

- **A.** Per ottenere numeri più piccoli
- **B.** Perché le 23 e le 0 risultino vicine
- **C.** Perché gli alberi lo richiedono

<details>
<summary>Risposta</summary>

**B.** Come numeri, 23 e 0 sono agli estremi opposti.

</details>

**2. Il target encoding calcolato su tutte le righe di training…**

- **A.** è sicuro
- **B.** è più lento
- **C.** include l'etichetta della riga stessa: è leakage

<details>
<summary>Risposta</summary>

**C.** Se una categoria ha un solo esempio, il suo valore coincide con l'etichetta.

</details>

## Per approfondire

- [scikit-learn: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Kaggle Learn: Feature Engineering](https://www.kaggle.com/learn/feature-engineering)

---

[← 11. Classi sbilanciate e calibrazione](../11-calibration-imbalance/README.it.md) &nbsp;·&nbsp; [13. Previsioni su serie temporali →](../13-time-series/README.it.md)
