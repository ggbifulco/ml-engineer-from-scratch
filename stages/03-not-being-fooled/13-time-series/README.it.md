[ML Engineer from scratch](../../../README.it.md) / [Non farsi ingannare](../README.it.md)

# Prevedere serie temporali

Riferimenti ingenui, validazione progressiva e feature di ritardo.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-not-being-fooled/13-time-series/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/time-series)

## Perché ti serve

Vendite, consumi, traffico, scorte: quasi ogni azienda deve prevedere numeri nel tempo. È anche il campo in cui è più facile illudersi, perché il passato somiglia al futuro abbastanza da far sembrare bravo qualsiasi modello.

## Come funziona

Una serie si può vedere come tendenza + stagionalità + eventi + rumore. Il lavoro si fa in tre mosse:

1. **Riferimento ingenuo**: ultimo valore, o stesso giorno della settimana precedente.
2. **Validazione progressiva**: addestri fino al giorno *t*, prevedi i successivi, avanzi, ripeti. È l'unica simulazione fedele.
3. **Modello**: statistico (ETS, ARIMA) per poche serie, gradient boosting con feature di ritardo per molte serie insieme, modelli pre-addestrati come punto di partenza rapido.

Per misurare, il **MASE** divide il tuo errore per quello del riferimento: sotto 1 stai aggiungendo valore. Evita il MAPE quando ci sono valori vicini a zero.

## Costruiscilo

Vendite con stagionalità settimanale, tendenza e promozioni. Confrontiamo il riferimento con un boosting su feature di ritardo, avanzando di una settimana alla volta.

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

Eseguilo: `python learn.py run 13`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
same day last week: 15.7   boosting: 8.1   ratio 0.51 (below 1 adds value)
unavoidable error with this noise is about 6.4
```

## In produzione

Chi decide le scorte non ha bisogno di un numero ma di un intervallo: usa la loss quantile per prevedere il 10°, 50° e 90° percentile e verifica che contengano la quota attesa di casi. Le serie nuove, senza storia, si prevedono imitando serie simili. Registra le previsioni quando le fai, non ricostruirle dopo.

## Dove si rompe

- **Il grafico che inganna.** Un modello che copia il valore di ieri sembra perfetto a occhio: è solo in ritardo di un giorno.
- **Feature future non disponibili.** Il meteo reale di domani non ce l'hai: addestra con le previsioni del tempo, non con le osservazioni.
- **Rotture strutturali.** Una pandemia o un nuovo concorrente rendono fuorviante lo storico precedente.

## Esercizio: Intervalli che mantengono la promessa

"Domani 120" vale poco senza "fra 100 e 145, otto volte su dieci". Confronta le previsioni con un errore indipendente dalla scala, poi costruisci un intervallo conforme, che copre quanto promesso qualunque sia il modello.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 13
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prevedi i consumi elettrici o i passaggi di un servizio di bici con dati pubblici. **È fatto quando** batti il riferimento stagionale su almeno 12 finestre progressive e l'intervallo all'80% contiene tra il 75 e l'85% dei valori reali.

## Controlla di aver capito

**1. Primo modello da provare su vendite giornaliere?**

- **A.** Un transformer
- **B.** Il valore dello stesso giorno della settimana scorsa
- **C.** La media di tutto lo storico

<details>
<summary>Risposta</summary>

**B.** Il riferimento stagionale è gratuito e sorprendentemente difficile da battere.

</details>

**2. Prevedi a 7 giorni. Quale ritardo minimo puoi usare come feature?**

- **A.** 1 giorno
- **B.** 3 giorni
- **C.** 7 giorni

<details>
<summary>Risposta</summary>

**C.** Al momento della previsione i valori più recenti non esistono ancora.

</details>

## Per approfondire

- [Forecasting: Principles and Practice (free book)](https://otexts.com/fpp3/)
- [Nixtla: open source forecasting libraries](https://nixtlaverse.nixtla.io/)

---

[← 12. Costruire feature che valgono](../12-feature-engineering/README.it.md) &nbsp;·&nbsp; [14. Una rete neurale completa in NumPy →](../../04-essential-deep-learning/14-neural-network/README.it.md)
