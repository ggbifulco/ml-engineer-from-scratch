[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Serie temporali: prevedere i prossimi giorni

Quante pagnotte infornare la settimana prossima? Scomponi le vendite, costruisci un modello che batte la regola ingenua e trasformi la previsione in una decisione, con il suo margine di errore.

[English](README.md) · Italiano &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/20-time-series/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/time-series)

## A cosa serve

Sono le sei di sera e una fornaia deve ordinare la farina per la settimana prossima. Se ne ordina poca, sabato resterà senza pane alle undici. Se ne ordina troppa, la butterà. Le serve un numero: quante pagnotte venderò ogni giorno?

È una delle domande più comuni nelle aziende. Quanti pacchi arriveranno, quanta corrente servirà, quante chiamate riceverà il centralino. I dati hanno tutti la stessa forma: un valore dopo l'altro, in ordine di tempo. Si chiama **serie temporale**.

Ed è anche un campo in cui è facilissimo illudersi. Il passato assomiglia al futuro quanto basta per far sembrare bravo qualsiasi modello. Fai un grafico con la curva vera e quella prevista, le vedi quasi sovrapposte, e pensi di avercela fatta. Spesso il modello sta solo ripetendo il valore di ieri.

In questa lezione seguirai la panetteria dall'inizio alla fine. Imparerai:

- a scomporre una serie in pezzi più semplici;
- a stabilire l'avversario da battere;
- a provare un modello come verrà usato davvero;
- a dire quanto può sbagliare la previsione;
- a passare dalla previsione alla decisione.

## Come funziona

### Tre pezzi in uno

Le vendite di una panetteria salgono e scendono in modo apparentemente confuso. Ma se guardi bene sono la somma di tre cose:

$$
y_t = T_t + S_t + R_t
$$

$y_t$ sono le vendite del giorno $t$. $T_t$ è la **tendenza** (*trend*), il movimento lento: la panetteria cresce un po' ogni mese. $S_t$ è la **stagionalità**, ciò che si ripete a intervalli fissi: il sabato si vende di più. $R_t$ è il **resto**, tutto quello che le prime due non spiegano.

![Le vendite scomposte in tendenza, effetto del giorno e resto](figures/parts.it.svg)

*Ogni riquadro ha la sua scala. I picchi rimasti in basso sono quasi tutti giorni di promozione.*

Le stagionalità possono essere più di una: l'ora del giorno, il giorno della settimana, il mese. E guardare il resto è istruttivo: se ci vedi ancora una forma, c'è qualcosa che non hai capito.

### L'avversario da battere

Prima del modello, scegli una **baseline**: una previsione che non costa niente.

- **Ingenua**: domani sarà come oggi.
- **Ingenua stagionale**: sabato prossimo sarà come sabato scorso.

Poi misuri tutti con lo stesso metro, per esempio l'**errore medio assoluto** (MAE, *mean absolute error*): di quante pagnotte sbagli in media, senza badare al segno. E confronti:

$$
\text{errore relativo} = \frac{\text{MAE del modello}}{\text{MAE della previsione ingenua}}
$$

Sotto 1 il modello aggiunge qualcosa. A 0,5 dimezza l'errore. Sopra 1 stai pagando un computer per fare peggio di "come la settimana scorsa". Una versione molto usata, il **MASE**, mette al denominatore l'errore ingenuo misurato sul passato: così puoi confrontare serie diverse.

Evita invece l'errore in percentuale (MAPE) quando i valori possono essere vicini a zero: sbagliare di 2 pagnotte quando ne hai venduta 1 fa "200% di errore", e quel giorno rovina la media dell'intero anno.

### Il trucco del grafico

![Una copia in ritardo sembra una previsione perfetta](figures/copycat.it.svg)

*La linea blu è la linea arancione spostata di un giorno. Non prevede niente, eppure a occhio convince.*

Per questo non si giudica una previsione guardando il grafico, ma confrontandola con la baseline.

### Provare come nella realtà

Dividere i giorni a caso, lo hai visto nella prima lezione del modulo, è barare. La prova onesta si chiama **walk-forward validation**, "validazione che avanza":

![La validazione che avanza di settimana in settimana](figures/walk.it.svg)

*A ogni giro il modello conosce solo il passato, prevede una settimana, poi quella settimana diventa passato.*

C'è un dettaglio che decide tutto: l'**orizzonte**, cioè quanto prima ti serve la previsione. La fornaia ordina una settimana in anticipo. Quando prevede sabato, l'ultimo giorno che conosce è sabato scorso. Quindi nessuna feature può usare dati più recenti di 7 giorni.

### Due famiglie di modelli

**Modelli statistici.** Lavorano su una serie alla volta. Il più semplice è lo **smoothing esponenziale**: tieni un livello, e ogni giorno lo sposti un po' verso ciò che è successo.

$$
\text{livello}_{t+1} = \text{livello}_t + \alpha \,(y_t - \text{livello}_t)
$$

$\alpha$ (alpha) sta tra 0 e 1 e dice quanto ti fidi dell'ultimo dato. Con 0,05 cambi idea lentamente, con 0,9 insegui ogni sbalzo.

![Smoothing con alpha piccolo e grande](figures/alpha.it.svg)

*Se il dato è rumoroso conviene la calma. Se il mondo cambia in fretta, conviene inseguire.*

Aggiungendo tendenza e stagionalità si ottiene la famiglia **ETS**. **ARIMA** è un'altra famiglia classica, che prevede partendo dai valori e dagli errori recenti.

**Modelli su tabella.** Trasformi la serie in una tabella: ogni riga è un giorno, le colonne sono le vendite di 7, 14, 21 giorni prima (i **lag**, "ritardi"), il giorno della settimana, le promozioni. Poi usi il gradient boosting. È la scelta più comune quando le serie sono tante, per esempio 5.000 prodotti in 200 negozi, perché un modello solo impara da tutte.

Con gli alberi serve un'attenzione. Rispondono sempre con medie di esempi già visti, quindi non sanno superare il massimo storico. Se le vendite crescono, si chiede al modello la **differenza** dal livello recente, e poi la si somma a quel livello.

### Un numero non basta

"Sabato 290 pagnotte" è una previsione incompleta. "Tra 278 e 302, otto volte su dieci" è molto più utile. Un modo semplice per ottenerlo è guardare gli errori fatti in passato: se nell'80% dei casi hai sbagliato di 12 pagnotte o meno, la fascia è la previsione più o meno 12.

![Sei settimane di previsioni con la fascia all'80%](figures/forecast.it.svg)

*I punti fuori dalla fascia non sono un difetto: all'80%, uno su cinque deve uscire.*

### Dalla previsione alla decisione

Il passo che quasi tutti dimenticano. Se restare senza pane costa quanto buttarlo, inforna la previsione. Ma se i costi sono diversi, no. La quantità migliore è un **quantile**, cioè il valore sotto cui cade una certa quota dei casi:

$$
q = \frac{\text{costo di averne troppo poco}}{\text{costo di averne troppo poco} + \text{costo di averne troppo}}
$$

Con 2 euro contro 0,50 viene $2/2{,}5 = 0{,}8$: inforna abbastanza da bastare 8 giorni su 10. È lo stesso ragionamento della soglia sulle frodi: i costi decidono dove mettersi.

## Scriviamo il codice

### Passo 1: due anni di pane

Costruiamo noi i dati, così conosciamo la verità: 200 pagnotte di partenza, una crescita lenta, un effetto per ogni giorno della settimana, 45 pagnotte in più nei giorni di promozione e un po' di caso. Poi misuriamo le due previsioni ingenue.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

days = pd.date_range("2024-01-01", periods=730)            # two years of a bakery
promo = (rng.random(730) < 0.1).astype(int)                # days with an offer, planned in advance
weekly = np.array([0, -5, -3, 2, 15, 40, 25])              # Monday to Sunday
y = 200 + 0.08 * np.arange(730) + weekly[days.day_of_week] + 45 * promo + rng.normal(0, 8, 730)

mae = lambda errors: np.abs(errors).mean()                 # mean absolute error
for name, lag in {"yesterday": 1, "seven days ago": 7}.items():
    print(f"repeat {name:14s} average error {mae(y[lag:] - y[:-lag]):.1f} loaves")
```
```text
repeat yesterday      average error 20.7 loaves
repeat seven days ago average error 15.4 loaves
```

"Come sette giorni fa" sbaglia di 15,4 pagnotte, "come ieri" di 20,7: il giorno della settimana conta. L'avversario da battere è 15,4.

### Passo 2: scomporre

Una media mobile di 7 giorni contiene sempre un lunedì, un martedì e così via: l'effetto del giorno si annulla e resta la tendenza. `center=True` prende tre giorni prima e tre dopo, quindi va bene per *capire* il passato, non per prevedere. Poi, per ogni giorno della settimana, facciamo la media di quanto si scosta dalla tendenza.

```python
trend = pd.Series(y).rolling(7, center=True).mean().to_numpy()   # a full week cancels the weekdays
ok = ~np.isnan(trend)
gap = y - trend
season = np.array([gap[ok & (days.day_of_week == d)].mean() for d in range(7)])
rest = gap - season[days.day_of_week]
print("trend, start and end:", trend[ok][[0, -1]].round(0))
print("Monday to Sunday:", season.round(0))
print("what is left:", np.nanstd(rest[promo == 0]).round(1), "on normal days")
```
```text
trend, start and end: [222. 274.]
Monday to Sunday: [-13. -17. -13.  -8.   5.  30.  16.]
what is left: 8.6 on normal days
```

Il sabato si vendono 30 pagnotte più della media, il martedì 17 in meno. Noi avevamo messo 40 e −5: i numeri sono più bassi di circa 10 perché sono scostamenti dalla media, e la media degli effetti che avevamo scelto è proprio 10,6. Il conto torna.

Quello che resta oscilla di 8,6 pagnotte. Il rumore vero era 8: abbiamo capito quasi tutto.

### Passo 3: smoothing esponenziale

Tolto l'effetto del giorno, proviamo quattro valori di $\alpha$. Ogni previsione usa solo i giorni precedenti: `out.append(level)` viene **prima** dell'aggiornamento.

```python
def smooth(y, alpha):                                      # the forecast for tomorrow, day by day
    level, out = y[0], []
    for value in y:
        out.append(level)
        level = level + alpha * (value - level)            # move a little towards what happened
    return np.array(out)

flat = y - season[days.day_of_week]                          # sales without the weekday effect
for alpha in (0.02, 0.1, 0.3, 0.9):
    print(f"alpha {alpha:.2f}: average error {mae((flat - smooth(flat, alpha))[100:]):.1f}")
```
```text
alpha 0.02: average error 9.9
alpha 0.10: average error 10.5
alpha 0.30: average error 11.4
alpha 0.90: average error 14.1
```

Vince la calma: 9,9 con $\alpha = 0{,}02$, 14,1 con 0,9. In questa panetteria il livello cambia lentamente e i giorni sono rumorosi. Con tre righe di codice siamo già molto sotto 15,4.

Un'avvertenza: queste sono previsioni per il **giorno dopo**, e l'effetto del giorno è stato calcolato su tutti i dati. La prova onesta arriva al passo 5.

### Passo 4: la tabella

`shift(7)` sposta la colonna in basso di sette righe: accanto a ogni giorno compare il valore di una settimana prima. `level` è la media di 28 giorni, ma ferma a una settimana fa: prima si sposta, poi si fa la media.

```python
HORIZON = 7                                                # we order flour a week ahead
df = pd.DataFrame({"y": y, "promo": promo, "weekday": days.day_of_week}, index=days)
for lag in (7, 14, 21, 28):
    df[f"lag {lag}"] = df["y"].shift(lag)                  # sales of `lag` days before
df["promo last week"] = df["promo"].shift(7)
df["level"] = df["y"].shift(HORIZON).rolling(28).mean()    # recent average, a week old
df = df.dropna()
print(df.iloc[0].round(0).to_string())
```
```text
y                  222.0
promo                0.0
weekday              6.0
lag 7              218.0
lag 14             266.0
lag 21             281.0
lag 28             232.0
promo last week      0.0
level              219.0
```

Leggi questa riga come farebbe la fornaia. È domenica (il giorno 6, perché lunedì è 0). Domenica scorsa ne ha vendute 218, quella prima 266. La settimana scorsa non c'erano promozioni, e nemmeno oggi. La media recente è 219. Quante ne venderà? In realtà 222.

La colonna "promo last week" è importante: se domenica scorsa c'era un'offerta, quel 218 era gonfiato e il modello deve saperlo.

### Passo 5: la prova onesta

A ogni giro: tutto il passato in `past`, i sette giorni dopo in `week`. Il modello impara quanto ci si scosta dal livello recente, e alla fine il livello si somma.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
inputs = [c for c in df if c != "y"]

def walk_forward(start):
    rows = []
    for t in range(start, len(df) - HORIZON + 1, HORIZON): # one week at a time
        past, week = df.iloc[:t], df.iloc[t:t + HORIZON]
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=0)
        model.fit(past[inputs], past["y"] - past["level"]) # learn the gap from the recent level
        rows.append(pd.DataFrame({"y": week["y"], "naive": week["lag 7"],
                                  "model": week["level"] + model.predict(week[inputs])}))
    return pd.concat(rows)

result = walk_forward(start=450)
print(f"{len(result) // 7} weeks of forecasts")
for name in ("naive", "model"):
    e = mae(result["y"] - result[name])
    share = e / mae(result["y"] - result["naive"])
    print(f"{name:6s} average error {e:.1f}, compared with naive {share:.2f}")
print(f"nobody can go below {8 * np.sqrt(2 / np.pi):.1f}")
```
```text
35 weeks of forecasts
naive  average error 15.4, compared with naive 1.00
model  average error 7.9, compared with naive 0.51
nobody can go below 6.4
```

Per 35 settimane di fila il modello sbaglia in media di 7,9 pagnotte, contro le 15,4 della regola ingenua: **la metà**. E non può scendere sotto 6,4, perché quella parte è puro caso.

Quel limite si calcola solo con dati finti. Nella realtà non lo conosci, ma esiste: se dopo tre mesi di lavoro l'errore non scende più, forse l'hai raggiunto.

### Passo 6: quanto può sbagliare

Usiamo gli errori delle prime 20 settimane per decidere la larghezza della fascia, e le ultime 15 per controllare se la promessa è mantenuta.

```python
errors = (result["y"] - result["model"]).to_numpy()
old, recent = errors[:140], errors[140:]                   # measure on old, check on recent
for coverage in (0.5, 0.8, 0.95):
    width = np.quantile(np.abs(old), coverage)
    print(f"promised {coverage:.0%}: plus or minus {width:4.1f}, "
          f"it held {np.mean(np.abs(recent) <= width):.0%} of the times")
```
```text
promised 50%: plus or minus  6.9, it held 51% of the times
promised 80%: plus or minus 12.2, it held 73% of the times
promised 95%: plus or minus 19.0, it held 95% of the times
```

La fascia al 50% e quella al 95% mantengono la promessa. Quella all'80% ha tenuto il 73% delle volte, un po' meno del dovuto. Con 105 giorni è un'oscillazione possibile, ma se succedesse per mesi vorrebbe dire che gli errori stanno crescendo e la fascia va allargata.

### Passo 7: quante infornarne

Una vendita persa costa 2 euro, una pagnotta buttata 50 centesimi. `extra` è quante pagnotte aggiungere alla previsione, scelto sugli errori vecchi e controllato su quelli recenti.

```python
COST_SHORT, COST_LEFT = 2.0, 0.5                           # euros: a missed sale, a wasted loaf
q = COST_SHORT / (COST_SHORT + COST_LEFT)
def cost(extra): return np.where(recent > extra, (recent - extra) * COST_SHORT,
                                 (extra - recent) * COST_LEFT).mean()
extra = np.quantile(old, q)
print(f"best quantile {q:.0%}: bake {extra:.1f} loaves more than the forecast")
print(f"cost a day: baking the forecast {cost(0):.2f} euros, a bit more {cost(extra):.2f}")
```
```text
best quantile 80%: bake 9.4 loaves more than the forecast
cost a day: baking the forecast 10.89 euros, a bit more 6.77
```

Infornando 9 pagnotte in più il costo scende da 10,89 a 6,77 euro al giorno, il 38% in meno. La previsione è rimasta identica: è migliorata la **decisione**.

![Il costo al variare delle pagnotte in più](figures/asymmetric.it.svg)

*La curva sale più in fretta a sinistra, dove si resta senza pane.*

Per eseguirlo: `python learn.py run 20`.

## In produzione

### Prevedere un quantile direttamente

Nel passo 7 abbiamo aggiunto la stessa quantità ogni giorno. Ma il sabato è più incerto del martedì. Il gradient boosting può imparare un quantile diverso per ogni situazione, con la **quantile loss**, che punisce in modo diverso gli errori in alto e in basso.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

models = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q).fit(X_past, y_past)
          for q in (0.1, 0.5, 0.9)}
low, middle, high = (models[q].predict(X_next) for q in (0.1, 0.5, 0.9))

splits = TimeSeriesSplit(n_splits=10, test_size=7)             # ten weeks, always in the future
scores = cross_val_score(models[0.5], X, y, cv=splits, scoring="neg_mean_absolute_error")
```

### Quale strumento scegliere

| Situazione | Da dove partire |
|---|---|
| Una serie, pochi anni di dati | Ingenua stagionale, poi ETS o ARIMA con `statsforecast` |
| Migliaia di serie simili | Gradient boosting su lag, con `mlforecast` o a mano |
| Tanti dati, relazioni complesse | Reti neurali per serie temporali |
| Pochissimo tempo o serie nuove | Un modello pre-addestrato, da confrontare sempre con l'ingenua |

I **modelli pre-addestrati** per serie temporali funzionano come gli LLM: hanno visto milioni di serie e prevedono la tua senza addestramento. Sono un ottimo secondo avversario. Non sempre vincono, soprattutto se hai informazioni che loro non vedono, come le promozioni.

### Salva la previsione quando la fai

Ogni lunedì scrivi in una tabella: data, giorno previsto, valore, fascia, versione del modello. Non ricostruirla dopo: i dati storici vengono corretti, e fra sei mesi non otterresti gli stessi numeri. Quella tabella è l'unica prova di quanto vale davvero il tuo modello.

### Eventi e prodotti nuovi

Feste, scioperi, partite, chiusure: tieni un calendario e usalo come feature. Per un prodotto nuovo, senza storia, parti da prodotti simili e allarga la fascia. Dopo poche settimane avrai abbastanza dati suoi.

### Quando il totale non torna

Se prevedi separatamente ogni negozio e poi il totale dell'azienda, le due cose non coincideranno. Decidi una regola: di solito si prevede il livello su cui si prende la decisione, e gli altri si ottengono sommando.

## Errori tipici

**Una feature arriva troppo tardi.** `shift(1)` va benissimo nel notebook, ma se ordini con sette giorni di anticipo il dato di ieri non ce l'hai ancora. Lo spostamento minimo è l'orizzonte.

**Usi il meteo vero.** Nello storico hai la temperatura misurata, ma per sabato prossimo avrai solo una previsione del tempo. Addestra il modello con le previsioni di allora, non con le misure.

**Confondi vendite e domanda.** Se alle undici il pane è finito, hai venduto 200 pagnotte ma ne volevano 260. Il modello impara 200 e la prossima volta resterai di nuovo senza. Segna i giorni in cui hai esaurito la merce.

**Valuti su una settimana sola.** Una settimana può essere fortunata. Servono almeno una decina di finestre, meglio se comprendono periodi diversi dell'anno.

**Il mondo cambia e il modello no.** Apre un supermercato di fronte. I due anni di storia raccontano un quartiere che non c'è più. Dai più peso ai dati recenti e controlla l'errore ogni settimana.

**Correggi la previsione a mano senza scriverlo.** Chi conosce il quartiere a volte sa cose che il modello non sa. Ma se le correzioni non vengono registrate, non saprai mai se aiutano o peggiorano.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Serie temporale | Una fila di valori in ordine di tempo |
| Tendenza (trend) | Il movimento lento, verso l'alto o verso il basso |
| Stagionalità | Ciò che si ripete a intervalli fissi, come la settimana |
| Baseline ingenua | Una previsione gratis, come "uguale a sette giorni fa" |
| MAE | Di quanto sbagli in media, ignorando il segno |
| MASE | L'errore diviso per quello della previsione ingenua sul passato |
| Orizzonte | Con quanto anticipo serve la previsione |
| Walk-forward validation | Imparare dal passato, prevedere il periodo dopo, avanzare |
| Lag | Il valore di qualche giorno prima, usato come feature |
| Smoothing esponenziale | Un livello che ogni giorno si sposta un po' verso l'ultimo dato |
| Quantile | Il valore sotto cui cade una certa quota dei casi |
| Quantile loss | La loss che insegna a prevedere un quantile |

## Esercizio: Giudicare una previsione e la sua fascia

- **`mase`** divide il tuo errore medio per quello della previsione ingenua stagionale, misurato sul passato. Sotto 1 fai meglio di "come la settimana scorsa". *Suggerimento: l'errore ingenuo confronta `history[season:]` con `history[:-season]`.*
- **`pinball`** è la quantile loss. Se prevedi il quantile 0,8, restare sotto il valore vero costa 0,8 per ogni unità, starci sopra 0,2. *Suggerimento: basta un `np.maximum` tra due espressioni.*
- **`conformal`** costruisce una fascia attorno a ogni previsione partendo dagli errori passati. La larghezza è l'errore che sta in una precisa posizione della classifica: `ceil((n + 1) * coverage)`. Quel `+ 1` è ciò che rende la promessa valida anche con pochi dati. Se la posizione supera `n`, non hai abbastanza errori per promettere tanto: la fascia è infinita.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 20
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Il livello è 200, oggi hai venduto 220 e $\alpha = 0{,}1$. Qual è la previsione per domani? E con $\alpha = 0{,}9$? *Suggerimento: l'errore è 20.*
2. **Costi capovolti.** Una torta persa costa 5 euro, una buttata 15. Quale quantile conviene? Controlla con il passo 7. *Suggerimento: questa volta `extra` sarà negativo.*
3. **Che cosa conta davvero?** Nel passo 5 togli una colonna alla volta e guarda quanto peggiora l'errore. *Suggerimento: comincia da "promo".*
4. **Un concorrente.** Togli 40 pagnotte al giorno dalle vendite dal giorno 600 in poi e riprova. Quante settimane servono al modello per riprendersi? *Suggerimento: calcola l'errore settimana per settimana con `groupby`.*

**Hai finito quando** su dati pubblici, come i noleggi di un servizio di bike sharing, batti la previsione ingenua stagionale su almeno 12 finestre walk-forward e la fascia all'80% contiene tra il 75 e l'85% dei valori veri.

## Mettiti alla prova

**1. Perché si parte da una previsione ingenua, come "uguale a sette giorni fa"?**

- **A.** Perché è sempre la migliore
- **B.** Perché dice quanto vale davvero il modello: se non la batte, non serve
- **C.** Perché è obbligatoria per legge

<details>
<summary>Risposta</summary>

**B.** Un errore di 7,9 pagnotte non dice nulla da solo. Sapere che la regola ingenua sbaglia di 15,4 gli dà un significato.

</details>

**2. Ordini la farina con sette giorni di anticipo. Quale informazione puoi usare per prevedere le vendite di sabato?**

- **A.** Le vendite di venerdì
- **B.** Le vendite di sabato mattina
- **C.** Le vendite di sabato scorso e le promozioni già in programma

<details>
<summary>Risposta</summary>

**C.** Al momento di decidere, venerdì non è ancora arrivato. Le promozioni sì, perché le hai decise tu.

</details>

**3. Che cosa fa la walk-forward validation?**

- **A.** Mescola i giorni e ne tiene un quinto per il test
- **B.** Addestra sul passato, prevede il periodo dopo, avanza e ripete
- **C.** Prevede tutto l'anno in una volta sola

<details>
<summary>Risposta</summary>

**B.** È quello che succederà davvero: ogni settimana conosci tutto fino a oggi e niente dopo.

</details>

**4. Perché al modello ad alberi chiediamo la differenza dal livello recente e non le vendite?**

- **A.** Perché gli alberi non sanno superare i valori già visti, e le vendite crescono
- **B.** Perché le vendite sono negative
- **C.** Perché così il file è più piccolo

<details>
<summary>Risposta</summary>

**A.** Un albero risponde con medie di esempi passati. Se il mese prossimo sarà il migliore di sempre, da solo non può dirlo.

</details>

**5. Restare senza pane costa 2 euro a pagnotta, buttarlo 0,50. Quanto conviene infornare?**

- **A.** Esattamente la previsione
- **B.** Un po' meno della previsione
- **C.** Un po' di più: il quantile dell'80%

<details>
<summary>Risposta</summary>

**C.** 2 / (2 + 0,5) = 0,8. Se un errore costa quattro volte l'altro, ci si sposta verso quello economico.

</details>

## Per approfondire

- [Forecasting: Principles and Practice (free book)](https://otexts.com/fpp3/)
- [scikit-learn: Lagged features for time series forecasting](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html)
- [Nixtla: open source forecasting libraries](https://nixtlaverse.nixtla.io/)

---

[← 19. Feature engineering: dare al modello le domande giuste](../19-feature-engineering/README.it.md) &nbsp;·&nbsp; [21. Anomaly detection: trovare quello che non dovrebbe esserci →](../21-anomaly-detection/README.it.md)
