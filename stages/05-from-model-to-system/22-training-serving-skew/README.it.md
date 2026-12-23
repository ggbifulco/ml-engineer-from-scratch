[ML Engineer from scratch](../../../README.it.md) / [Dal modello al sistema](../README.it.md)

# Lo scarto tra training e produzione

Una sola definizione per ogni feature, calcolata al momento giusto.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-from-model-to-system/22-training-serving-skew/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/training-serving-skew)

## Perché ti serve

Il modello va benissimo offline e male in produzione, senza un solo errore nei log. Molto spesso la causa è banale: la stessa feature calcolata in due modi. In SQL per l'addestramento, in un altro linguaggio per il servizio, con un arrotondamento o un fuso orario diverso.

## Come funziona

Le differenze nascono in tre punti:

- **Codice**: due implementazioni della stessa formula. Rimedio: una funzione sola, usata in entrambi i posti.
- **Tempo**: in addestramento usi il valore di oggi per un evento di marzo. Rimedio: join *as-of*, che prende l'ultimo valore noto prima dell'evento.
- **Freschezza**: in training l'aggregato è esatto, in produzione è aggiornato una volta a notte. Rimedio: simula lo stesso ritardo in addestramento.

La verifica definitiva è il **confronto diretto**: registra le feature usate in produzione, ricalcolale offline per le stesse richieste, conta le differenze.

## Costruiscilo

Un join sbagliato e uno corretto nel tempo, poi un controllo automatico che scopre un'implementazione divergente.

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

Eseguilo: `python learn.py run 22`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
latest value (leaks the future): [50, 90, 90, 50]
as of the event                : [nan, 10.0, 20.0, 50.0]
shared function: 0.0% mismatched
rewritten one  : 100.0% mismatched, e.g. input (73.37240269810208, None) -> offline 1.0, online 0.0
```

## In produzione

Salva le feature **insieme alla previsione**: nel tempo diventano il miglior dataset di addestramento possibile, perché sono esattamente ciò che il modello ha visto. Fai girare il controllo di parità ogni giorno su un campione e avvisa oltre l'1% di differenze. Un feature store risolve gli stessi problemi per molti team, al prezzo di un sistema in più da gestire.

## Dove si rompe

- **Data dell'evento e data di disponibilità confuse.** Un bonifico del 3 marzo caricato il 5 non era noto il 4.
- **Mancanti trattati diversamente.** `NaN` offline, `0` online: per il modello sono due mondi.
- **Il modello cambia i propri dati.** Se blocchi le transazioni sospette non saprai mai se lo erano. Lascia passare una piccola quota casuale, dove il rischio lo consente.

## Esercizio: Un controllo di parità che si spiega

"Il 2% delle righe differisce" non dice a nessuno cosa correggere. Confronta le feature offline e online e indica la **causa** probabile di ogni differenza: valori mancanti gestiti diversamente, unità sbagliata, arrotondamento.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 22
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Per un modello esistente scrivi il controllo di parità su cinque feature. **È fatto quando** hai trovato una differenza e l'hai corretta, oppure hai una settimana di confronti sotto lo 0,1%.

## Controlla di aver capito

**1. Cos'è un join corretto nel tempo?**

- **A.** Un join tra tabelle dello stesso giorno
- **B.** Un join che usa per ogni evento solo i valori noti in quel momento
- **C.** Un join eseguito in tempo reale

<details>
<summary>Risposta</summary>

**B.** Altrimenti il training vede valori aggiornati dopo l'evento.

</details>

**2. Serve subito un feature store?**

- **A.** Sì, sempre
- **B.** Solo con il deep learning
- **C.** No: spesso basta una funzione condivisa e una tabella

<details>
<summary>Risposta</summary>

**C.** Conviene quando molti modelli e team riusano le stesse feature in tempo reale.

</details>

## Per approfondire

- [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)
- [Feast: open source feature store](https://docs.feast.dev/)

---

[← 21. Mettere un modello dietro un'API](../21-model-serving/README.it.md) &nbsp;·&nbsp; [23. A/B test per modelli →](../../06-keeping-it-alive/23-ab-testing/README.it.md)
