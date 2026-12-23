[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Previsioni su serie temporali

Baseline ingenue, walk-forward validation e lag feature.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/13-time-series/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/time-series)

## A cosa serve

Vendite, consumi, traffico, scorte: quasi ogni azienda deve prevedere numeri nel tempo. È anche il campo in cui è più facile illudersi, perché il passato somiglia abbastanza al futuro da far sembrare bravo qualsiasi modello.

## Come funziona

Una serie si può vedere come la somma di trend, stagionalità, eventi e rumore. Il lavoro si svolge in tre passaggi:

1. **Baseline ingenua**: l'ultimo valore, oppure quello dello stesso giorno della settimana precedente.
2. **Walk-forward validation**: fai il training fino al giorno *t*, prevedi i giorni successivi, vai avanti e ripeti. È l'unico modo per simulare fedelmente la realtà.
3. **Modello**: statistico (ETS, ARIMA) per poche serie, gradient boosting con lag feature per tante serie insieme, modelli pre-addestrati se vuoi partire in fretta.

Per misurare si usa il **MASE**, che divide il tuo errore per quello della baseline: sotto 1 il modello sta dando un contributo. Evita il MAPE quando ci sono valori vicini a zero.

## Scriviamo il codice

Usiamo vendite con stagionalità settimanale, trend e promozioni. Confrontiamo la baseline con un boosting su lag feature, avanzando di una settimana alla volta.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0)

days = pd.date_range("2024-01-01", periods=730)
promo = rng.random(730) < 0.1                                    # planned, so known in advance
week = np.array([0, -5, -3, 2, 15, 40, 25])[days.day_of_week]
sales = 200 + 0.08 * np.arange(730) + week + 45 * promo + rng.normal(0, 8, 730)
df = pd.DataFrame({"y": sales, "promo": promo.astype(int), "dow": days.day_of_week}, index=days)

H = 7                                                            # we forecast 7 days ahead
for lag in (7, 14, 21, 28): df[f"lag{lag}"] = df["y"].shift(lag)
df["promo_lag7"] = df["promo"].shift(7)                          # was last week inflated by a promo?
df["level"] = df["y"].shift(H).rolling(28).mean()                # recent level, using only the past
features = [c for c in df if c != "y"]
df = df.dropna()

def rolling_eval(start, step=H):
    err_model, err_naive = [], []
    for t in range(start, len(df) - H + 1, step):
        tr, te = df.iloc[:t], df.iloc[t:t + H]
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=0)
        m.fit(tr[features], tr["y"] - tr["level"])               # predict the gap from the level:
        pred = m.predict(te[features]) + te["level"]             # trees cannot extrapolate a trend
        err_model += list((pred - te["y"]).abs()); err_naive += list((te["lag7"] - te["y"]).abs())
    return np.mean(err_model), np.mean(err_naive)

model, naive = rolling_eval(start=500)
print(f"same day last week: {naive:.1f}   boosting: {model:.1f}   ratio {model / naive:.2f} (below 1 adds value)")
print("unavoidable error with this noise is about", round(8 * np.sqrt(2 / np.pi), 1))
```

Per eseguirlo: `python learn.py run 13`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
same day last week: 15.7   boosting: 8.1   ratio 0.51 (below 1 adds value)
unavoidable error with this noise is about 6.4
```

## In produzione

A chi decide le scorte non serve un numero, serve un intervallo: usa la quantile loss per stimare il 10°, il 50° e il 90° percentile e verifica che i casi reali ci cadano dentro nella percentuale prevista. Per le serie nuove, che non hanno storico, si parte da serie simili. Salva le previsioni nel momento in cui le fai, non ricostruirle dopo.

## Errori tipici

- **Il grafico che inganna.** Un modello che copia il valore di ieri a occhio sembra perfetto, ma è solo in ritardo di un giorno.
- **Feature del futuro che non avrai.** Il meteo reale di domani non lo conosci: nel training usa le previsioni del tempo, non le osservazioni.
- **Cambiamenti strutturali.** Dopo una pandemia o l'arrivo di un concorrente, lo storico precedente può portarti fuori strada.

## Esercizio: Intervalli di previsione affidabili

"Domani 120" serve a poco se non aggiungi "tra 100 e 145, otto volte su dieci". Confronta le previsioni con un errore che non dipende dalla scala, poi costruisci un intervallo con la conformal prediction, che garantisce la copertura promessa con qualsiasi modello.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 13
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Con dati pubblici, prevedi i consumi elettrici o i noleggi di un servizio di bike sharing. **Hai finito quando** batti la baseline stagionale su almeno 12 finestre walk-forward e l'intervallo all'80% contiene tra il 75 e l'85% dei valori reali.

## Mettiti alla prova

**1. Qual è il primo modello da provare sulle vendite giornaliere?**

- **A.** Un transformer
- **B.** Il valore dello stesso giorno della settimana scorsa
- **C.** La media di tutto lo storico

<details>
<summary>Risposta</summary>

**B.** La baseline stagionale non costa nulla ed è sorprendentemente difficile da battere.

</details>

**2. Fai previsioni a 7 giorni. Qual è il lag minimo che puoi usare come feature?**

- **A.** 1 giorno
- **B.** 3 giorni
- **C.** 7 giorni

<details>
<summary>Risposta</summary>

**C.** Nel momento in cui fai la previsione, i valori più recenti non esistono ancora.

</details>

## Per approfondire

- [Forecasting: Principles and Practice (free book)](https://otexts.com/fpp3/)
- [Nixtla: open source forecasting libraries](https://nixtlaverse.nixtla.io/)

---

[← 12. Feature engineering: costruire feature utili](../12-feature-engineering/README.it.md) &nbsp;·&nbsp; [14. Una rete neurale completa in NumPy →](../../04-essential-deep-learning/14-neural-network/README.it.md)
