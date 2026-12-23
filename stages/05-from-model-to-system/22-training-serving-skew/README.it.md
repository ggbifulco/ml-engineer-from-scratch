[ML Engineer from scratch](../../../README.it.md) / [Dal modello alla produzione](../README.it.md)

# Training-serving skew: quando offline e produzione non coincidono

Una sola definizione per ogni feature, calcolata con i dati disponibili in quel momento.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/22-training-serving-skew/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/training-serving-skew)

## A cosa serve

Il modello va benissimo offline e male in produzione, senza neanche un errore nei log. Molto spesso la causa è banale: la stessa feature è calcolata in due modi diversi, per esempio in SQL per il training e in un altro linguaggio per il servizio, con un arrotondamento o un fuso orario che non coincide.

## Come funziona

Le differenze nascono in tre punti:

- **Codice**: ci sono due implementazioni della stessa formula. La soluzione è una funzione sola, usata da entrambe le parti.
- **Tempo**: nel training usi il valore di oggi per un evento di marzo. La soluzione è un join *point-in-time*, che prende l'ultimo valore noto prima dell'evento.
- **Aggiornamento**: nel training l'aggregato è esatto, in produzione viene aggiornato una volta a notte. La soluzione è simulare lo stesso ritardo anche nel training.

La verifica definitiva è il **confronto diretto**: registri le feature usate in produzione, le ricalcoli offline per le stesse richieste e conti le differenze.

## Scriviamo il codice

Mettiamo a confronto un join sbagliato e uno point-in-time, poi scriviamo un controllo automatico che scopre quando le due implementazioni danno risultati diversi.

```python
import numpy as np, pandas as pd

# Feature history: each row says from when a value was KNOWN (not when it happened)
history = pd.DataFrame({"user": [1, 1, 1, 2], "score": [10, 20, 90, 50],
                        "known_at": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-15", "2026-01-10"])})
events = pd.DataFrame({"user": [1, 1, 2, 2], "label": [0, 1, 0, 1],
                       "at": pd.to_datetime(["2026-01-20", "2026-03-01", "2026-01-05", "2026-03-01"])})

latest = events.merge(history.groupby("user").tail(1)[["user", "score"]], on="user")
as_of = pd.merge_asof(events.sort_values("at"), history.sort_values("known_at"),
                      left_on="at", right_on="known_at", by="user", direction="backward")
print("latest value (leaks the future):", latest.sort_values("at")["score"].tolist())
print("as of the event                :", as_of["score"].tolist())

# One definition, used by both the batch job and the API
def spend_ratio(amount: float, avg_30d: float | None) -> float:
    """Amount relative to the customer's habit. No history: neutral value 1."""
    return 1.0 if not avg_30d else round(amount / avg_30d, 4)

def reimplemented(amount, avg_30d):                 # what someone rewrote in the serving code
    return 0.0 if not avg_30d else float(int(amount / avg_30d))

rng = np.random.default_rng(0)
requests = [(float(a), None if rng.random() < .1 else float(m))
            for a, m in zip(rng.gamma(2, 40, 2000), rng.gamma(4, 20, 2000))]

def parity(offline, online, tol=1e-6):
    a = np.array([offline(*r) for r in requests]); b = np.array([online(*r) for r in requests])
    bad = np.abs(a - b) > tol
    i = int(bad.argmax())
    return f"{bad.mean():.1%} mismatched" + (f", e.g. input {requests[i]} -> offline {a[i]}, online {b[i]}" if bad.any() else "")

print("shared function:", parity(spend_ratio, spend_ratio))
print("rewritten one  :", parity(spend_ratio, reimplemented))
```

Per eseguirlo: `python learn.py run 22`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
latest value (leaks the future): [50, 90, 90, 50]
as of the event                : [nan, 10.0, 20.0, 50.0]
shared function: 0.0% mismatched
rewritten one  : 100.0% mismatched, e.g. input (73.37240269810208, None) -> offline 1.0, online 0.0
```

## In produzione

Salva le feature **insieme alla predizione**: con il tempo diventeranno il miglior training set possibile, perché sono esattamente ciò che il modello ha visto. Ogni giorno confronta un campione delle feature offline e online, e fai partire un alert se le differenze superano l'1%. Un feature store risolve gli stessi problemi per molti team, ma è un sistema in più da gestire.

## Errori tipici

- **Confondere la data dell'evento con quella in cui il dato è disponibile.** Un bonifico del 3 marzo caricato il 5, il giorno 4 non lo conosceva nessuno.
- **Valori mancanti gestiti in modo diverso.** `NaN` offline e `0` online: per il modello sono due cose completamente diverse.
- **Il modello influenza i propri dati.** Se blocchi le transazioni sospette, non saprai mai se lo erano davvero. Dove il rischio lo consente, lasciane passare una piccola quota casuale.

## Esercizio: Differenze tra offline e online, con la causa

"Il 2% delle righe è diverso" non fa capire a nessuno che cosa correggere. Confronta le feature offline con quelle online e indica la **causa** probabile di ogni differenza: valori mancanti gestiti in modo diverso, unità di misura sbagliata, arrotondamento.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 22
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Per un modello esistente scrivi un controllo che confronti cinque feature tra offline e online. **Hai finito quando** hai trovato e corretto una differenza, oppure hai una settimana di confronti sotto lo 0,1%.

## Mettiti alla prova

**1. Che cos'è un join point-in-time?**

- **A.** Un join tra tabelle dello stesso giorno
- **B.** Un join che per ogni evento usa solo i valori noti in quel momento
- **C.** Un join eseguito in tempo reale

<details>
<summary>Risposta</summary>

**B.** Altrimenti nel training finiscono valori aggiornati dopo l'evento.

</details>

**2. Serve subito un feature store?**

- **A.** Sì, sempre
- **B.** Solo con il deep learning
- **C.** No: spesso bastano una funzione condivisa e una tabella

<details>
<summary>Risposta</summary>

**C.** Conviene quando tanti modelli e team usano le stesse feature in tempo reale.

</details>

## Per approfondire

- [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)
- [Feast: open source feature store](https://docs.feast.dev/)

---

[← 21. Esporre un modello con un'API](../21-model-serving/README.it.md) &nbsp;·&nbsp; [23. A/B test per i modelli →](../../06-keeping-it-alive/23-ab-testing/README.it.md)
