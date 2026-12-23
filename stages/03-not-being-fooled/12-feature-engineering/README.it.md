[ML Engineer from scratch](../../../README.it.md) / [Non farsi ingannare](../README.it.md)

# Costruire feature che valgono

Categorie, date, aggregati e target encoding senza imbrogliare.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/12-feature-engineering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/feature-engineering)

## Perché ti serve

Sui dati tabellari una feature azzeccata vale più di cento prove di iperparametri. "Importo" dice poco, "importo diviso per la spesa media del cliente" dice quasi tutto. Le feature sono il punto in cui la conoscenza del dominio entra nel modello.

## Come funziona

Le trasformazioni che ripagano più spesso:

- **Rapporti e differenze** rispetto a un riferimento: il cliente, la categoria, il mese precedente.
- **Aggregati nel tempo**: conteggi e medie negli ultimi 7 e 30 giorni, calcolati solo sul passato.
- **Tempo ciclico**: ora e mese su un cerchio, con seno e coseno.
- **Categorie**: one-hot se sono poche, **target encoding** se sono molte. Quest'ultimo sostituisce la categoria con la media dell'obiettivo, ma solo **out-of-fold** e con uno smussamento verso la media globale.
- **Valori mancanti**: il fatto che un dato manchi è spesso informativo. Aggiungi un indicatore.

## Costruiscilo

Target encoding fatto male e fatto bene, su categorie che **non hanno alcun effetto** sull'obiettivo.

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

Eseguilo: `python learn.py run 12`. Sulla CPU di un portatile stampa (i tempi cambiano):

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

Ogni feature è codice da mantenere. Aggiungila solo se migliora la validazione oltre il rumore, e prova periodicamente a toglierle a gruppi. Tieni un catalogo: definizione, fonte, momento di disponibilità, responsabile. La parte difficile non è calcolarla nel notebook ma calcolarla **identica** al momento della previsione.

## Dove si rompe

- **Finestre che includono il presente.** Una media "ultimi 30 giorni" che contiene la transazione da giudicare è una fuga.
- **Categorie nuove in produzione.** Un negozio aperto ieri non ha codifica: prevedi un valore di riserva.
- **Importanza delle feature presa alla lettera.** Quella basata sugli alberi favorisce colonne con molti valori. Preferisci la permutazione su dati di validazione.

## Esercizio: Feature come erano note in quel momento

Molti risultati eccellenti offline che crollano in produzione nascono qui: una feature calcolata con dati arrivati dopo. Scrivi il join "al momento giusto" e un aggregato su finestra mobile che non guardino mai avanti.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 12
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Su un dataset con transazioni crea dieci feature, ciascuna con un'ipotesi scritta prima. **È fatto quando** sai dire quali ipotesi hanno retto e il modello finale ne usa al massimo cinque.

## Controlla di aver capito

**1. Perché codificare l'ora del giorno con seno e coseno?**

- **A.** Per renderla più piccola
- **B.** Perché le 23 e le 0 risultino vicine
- **C.** Perché gli alberi lo richiedono

<details>
<summary>Risposta</summary>

**B.** Come numero, 23 e 0 sono agli estremi opposti.

</details>

**2. Il target encoding calcolato su tutte le righe di training…**

- **A.** è sicuro
- **B.** è più lento
- **C.** include l'etichetta della riga stessa: è leakage

<details>
<summary>Risposta</summary>

**C.** Una categoria con un solo esempio diventa l'etichetta stessa.

</details>

## Per approfondire

- [scikit-learn: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Kaggle Learn: Feature Engineering](https://www.kaggle.com/learn/feature-engineering)

---

[← 11. Classi rare e probabilità oneste](../11-calibration-imbalance/README.it.md) &nbsp;·&nbsp; [13. Prevedere serie temporali →](../13-time-series/README.it.md)
