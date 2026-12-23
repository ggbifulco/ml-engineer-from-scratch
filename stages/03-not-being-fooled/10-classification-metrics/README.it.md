[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Scegliere la metrica giusta

Precision, recall, ROC e PR: la metrica si decide prima del modello.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/10-classification-metrics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/classification-metrics)

## A cosa serve

Si ottimizza quello che si misura. Se scegli la metrica per abitudine, il team può passare mesi a migliorare un numero che all'azienda non interessa. La metrica va scelta parlando con chi userà il modello, e va fatto prima del training.

## Come funziona

Tutto parte da quattro conteggi: veri e falsi positivi, veri e falsi negativi.

- **Precision**: tra i casi segnalati, quanti sono veri? Conta quando ogni segnalazione richiede lavoro.
- **Recall**: tra i casi veri, quanti ne ho trovati? Conta quando perderne uno è grave.
- **F1**: la media armonica delle due, utile solo se per te hanno davvero lo stesso peso.
- **ROC AUC**: la probabilità che un positivo riceva un punteggio più alto di un negativo. Non dipende da quanto è rara la classe, quindi può sembrare ottima anche quando la precision è pessima.
- **Average precision** (area sotto la curva PR): tiene conto della rarità ed è più onesta sulle classi rare.

Alla metrica principale affianca sempre una **metrica di controllo**: il risultato peggiore tra i sottogruppi importanti.

## Scriviamo il codice

Valutiamo lo stesso identico modello con i positivi al 50% e poi all'1%: la ROC AUC non si muove, la precision crolla.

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

Per eseguirlo: `python learn.py run 10`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
positives  50%: ROC AUC 0.920  AP 0.921  precision 0.84  recall 0.84  accuracy of 'always no' 49.9%
positives   1%: ROC AUC 0.920  AP 0.281  precision 0.05  recall 0.84  accuracy of 'always no' 99.0%
recall overall 0.76, on the small group 0.21
```

## In produzione

Prima di iniziare metti per iscritto quale decisione guiderà la metrica, da quale valore il modello diventa utile e che risultati dà oggi il processo senza modello. Riporta sempre un intervallo di confidenza e la dimensione di ogni sottogruppo. In produzione la percentuale di positivi cambia: ricalcola la precision su dati recenti e non fidarti di quella del notebook.

## Errori tipici

- **Confondere media macro e micro.** Con classi sbilanciate raccontano due storie diverse: specifica sempre quale stai usando.
- **Confrontare i modelli con la soglia a 0,5.** Magari uno dei due è soltanto calibrato peggio. Confronta le curve, oppure fissa la recall.
- **Etichette imperfette.** Se gli annotatori sono d'accordo tra loro nel 92% dei casi, un modello al 97% sta imparando le loro abitudini.

## Esercizio: Metriche con intervallo di confidenza

Nella realtà i requisiti suonano così: "Voglio una precision del 90%". Calcola la recall che si può ottenere con quella precision e la soglia da usare, gestendo correttamente i punteggi uguali. Poi aggiungi un intervallo di confidenza bootstrap che funzioni con qualsiasi metrica.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 10
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Per tre prodotti che conosci (antispam, diagnosi, raccomandazioni) scegli una metrica principale e una di controllo. **Hai finito quando** per ognuno sai descrivere un modello che migliora la metrica ma peggiora il prodotto, e come te ne accorgeresti.

## Mettiti alla prova

**1. Le frodi sono lo 0,1% dei casi e un modello ha il 99,9% di accuracy. È un buon modello?**

- **A.** Sì, eccellente
- **B.** Non si può dire: rispondendo sempre 'no' si ottiene lo stesso numero
- **C.** Sì, se il test set è grande

<details>
<summary>Risposta</summary>

**B.** L'accuracy va sempre confrontata con quella della risposta più banale.

</details>

**2. Il team può controllare 100 casi al giorno. Quale metrica conta?**

- **A.** La precision sui primi 100
- **B.** La ROC AUC
- **C.** L'accuracy

<details>
<summary>Risposta</summary>

**A.** Solo quei 100 casi diventano lavoro, quindi conta quanti sono veri.

</details>

## Per approfondire

- [scikit-learn: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [The Precision-Recall Plot Is More Informative than the ROC Plot](https://doi.org/10.1371/journal.pone.0118432)

---

[← 9. Dividere i dati ed evitare il leakage](../09-data-splits-leakage/README.it.md) &nbsp;·&nbsp; [11. Classi sbilanciate e calibrazione →](../11-calibration-imbalance/README.it.md)
