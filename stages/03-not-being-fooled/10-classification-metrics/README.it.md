[ML Engineer from scratch](../../../README.it.md) / [Non farsi ingannare](../README.it.md)

# Metriche che rispondono alla domanda giusta

Precision, recall, ROC e PR: scegliere il numero prima del modello.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/10-classification-metrics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/classification-metrics)

## Perché ti serve

Ottimizzi ciò che misuri. Una metrica scelta per abitudine porta il team a migliorare per mesi un numero che all'azienda non interessa. Scegliere la metrica è una conversazione con chi userà il modello, e va fatta prima di addestrare.

## Come funziona

Tutto nasce da quattro conteggi: veri e falsi positivi, veri e falsi negativi.

- **Precision**: tra i segnalati, quanti sono veri? Conta quando ogni allarme costa lavoro.
- **Recall**: tra i veri, quanti ho trovato? Conta quando perderne uno è grave.
- **F1**: media armonica delle due, utile solo se pesano davvero uguale.
- **ROC AUC**: probabilità che un positivo riceva un punteggio più alto di un negativo. Non dipende dalla prevalenza, e con classi rare può sembrare ottima mentre la precision è pessima.
- **Average precision** (area PR): segue la prevalenza ed è più onesta sulle classi rare.

Affianca sempre una **metrica guardiano**: il risultato peggiore tra i sottogruppi importanti.

## Costruiscilo

Lo stesso identico modello valutato con positivi al 50% e all'1%: ROC AUC non si muove, la precision crolla.

```python
import numpy as np
rng = np.random.default_rng(0)

def roc_auc(y, s):                                       # via ranks: P(score_pos > score_neg)
    r = np.empty(len(s)); r[s.argsort()] = np.arange(1, len(s) + 1)
    p = y.sum(); n = len(y) - p
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)

def average_precision(y, s):
    y = y[s.argsort()[::-1]]
    precision = y.cumsum() / np.arange(1, len(y) + 1)
    return precision[y == 1].mean()                      # mean precision at each hit

def at_threshold(y, s, t):
    f = s >= t; tp = (f & (y == 1)).sum()
    return tp / max(f.sum(), 1), tp / y.sum()

def population(n, rate):
    y = (rng.random(n) < rate).astype(int)
    return y, rng.normal(size=n) + 2 * y                 # same separation whatever the rate

for rate in (0.5, 0.01):
    y, s = population(100_000, rate)
    p, r = at_threshold(y, s, 1.0)
    print(f"positives {rate:4.0%}: ROC AUC {roc_auc(y, s):.3f}  AP {average_precision(y, s):.3f}  "
          f"precision {p:.2f}  recall {r:.2f}  accuracy of 'always no' {1 - y.mean():.1%}")

y, s = population(50_000, 0.01)                          # guardrail: a subgroup hidden by the average
group = rng.random(50_000) < 0.1
s[group & (y == 1)] -= 2                                 # the model is blind on this 10%
print("recall overall %.2f, on the small group %.2f" % (at_threshold(y, s, 1.0)[1], at_threshold(y[group], s[group], 1.0)[1]))
```

Eseguilo: `python learn.py run 10`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
positives  50%: ROC AUC 0.920  AP 0.921  precision 0.84  recall 0.84  accuracy of 'always no' 49.9%
positives   1%: ROC AUC 0.920  AP 0.281  precision 0.05  recall 0.84  accuracy of 'always no' 99.0%
recall overall 0.76, on the small group 0.21
```

## In produzione

Scrivi la scheda della metrica prima di iniziare: quale decisione guida, quale valore rende il modello utile, qual è il risultato del processo attuale senza modello. Riporta sempre un intervallo di incertezza e la dimensione di ogni sottogruppo. In produzione la prevalenza cambia: ricalcola la precision sui dati recenti, non fidarti di quella del notebook.

## Dove si rompe

- **Media macro e micro confuse.** Con classi sbilanciate raccontano due storie diverse: dichiara quale usi.
- **Confrontare modelli a soglia 0,5.** Magari uno è solo meno calibrato. Confronta le curve o fissa il recall.
- **Etichette imperfette.** Se gli annotatori concordano al 92%, un modello al 97% sta imparando le loro manie.

## Esercizio: Metriche con la barra d'errore

"Voglio il 90% di precision" è il modo in cui si formulano davvero i requisiti. Restituisci il recall ottenibile a quella precision e la soglia da usare, gestisci bene i punteggi uguali, poi aggiungi un intervallo bootstrap a qualunque metrica.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 10
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Per tre prodotti che conosci (antispam, diagnosi, raccomandazioni) scegli metrica principale e guardiano. **È fatto quando** per ciascuno sai descrivere un modello che migliora la metrica e peggiora il prodotto, e come te ne accorgeresti.

## Controlla di aver capito

**1. Frodi allo 0,1%. Un modello ha il 99,9% di accuratezza. È buono?**

- **A.** Sì, eccellente
- **B.** Non si può dire: dire sempre 'no' dà lo stesso numero
- **C.** Sì, se il test è grande

<details>
<summary>Risposta</summary>

**B.** L'accuratezza va sempre confrontata con quella della risposta banale.

</details>

**2. Il team può controllare 100 casi al giorno. Quale metrica conta?**

- **A.** Precision sui primi 100
- **B.** ROC AUC
- **C.** Accuratezza

<details>
<summary>Risposta</summary>

**A.** Solo quei 100 diventano lavoro: conta quanti sono veri.

</details>

## Per approfondire

- [scikit-learn: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [The Precision-Recall Plot Is More Informative than the ROC Plot](https://doi.org/10.1371/journal.pone.0118432)

---

[← 9. Dividere i dati e fermare il leakage](../09-data-splits-leakage/README.it.md) &nbsp;·&nbsp; [11. Classi rare e probabilità oneste →](../11-calibration-imbalance/README.it.md)
