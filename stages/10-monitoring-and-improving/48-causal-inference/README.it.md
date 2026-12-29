[ML Engineer from scratch](../../../README.it.md) / [Monitorare e migliorare](../README.it.md)

# Causal inference: misurare un effetto senza A/B test

Chi riceve il coupon spende di più. Ma è merito del coupon? Impari a distinguere causa e correlazione quando non puoi fare un esperimento, con quattro metodi, i controlli che li smentiscono e i loro limiti.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/48-causal-inference/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/causal-inference)

## A cosa serve

Il marketing presenta un grafico: chi ha ricevuto un coupon spende 51 euro al mese, chi non l'ha ricevuto 35. "Sono 16 euro in più a testa. Mandiamolo a tutti."

Tu fai una domanda sola: **a chi lo avete mandato?** "Ai clienti migliori, ovviamente."

Allora il grafico non dice niente sul coupon. Dice che i clienti migliori spendono di più, e lo sapevamo già. Forse il coupon vale 16 euro, forse 4, forse li fa perdere.

Il modo più sicuro di scoprirlo è un A/B test: si tira a sorte chi lo riceve. Ma spesso non si può. La campagna è già finita. Il cambiamento riguarda una città intera. Non è giusto negare una cura, o alzare il prezzo a caso. Restano i dati di quello che è successo.

La **causal inference** è il metodo per ricavarne una risposta sulle cause, sapendo quali ipotesi stai facendo. Non è un algoritmo: è un modo di ragionare. Nei ruoli senior conta molto, perché le decisioni costose si prendono quasi sempre senza un esperimento.

## Come funziona

### Il mondo che non vedi

Per ogni persona esistono due futuri: la spesa **con** il coupon, $Y(1)$, e quella **senza**, $Y(0)$. L'effetto su di lei è la differenza. Il guaio è che ne vedi sempre uno solo.

Si può però stimare l'effetto **medio**, se si trovano persone senza coupon che somiglino abbastanza a quelle che l'hanno avuto:

$$\text{effetto medio} = \mathbb{E}\,[\,Y(1) - Y(0)\,]$$

La lettera $\mathbb{E}$ indica la media su tutti. L'A/B test funziona perché il sorteggio rende i due gruppi simili in *tutto*, anche in ciò che non hai misurato. Senza sorteggio, la somiglianza va costruita, e difesa.

### Tre posti per una terza variabile

Chiama $T$ il trattamento (il coupon), $Y$ il risultato (la spesa) e $Z$ un'altra variabile. Disegna le frecce: ognuna vuol dire "influenza".

![Tre posti per una terza variabile](figures/shapes.it.svg)

*La stessa variabile va usata o ignorata a seconda delle frecce. I dati, da soli, non te lo dicono.*

- **Causa comune** (*confounder*). La fedeltà fa ricevere il coupon e fa spendere. Va corretta, altrimenti si scambia il suo effetto per quello del coupon.
- **In mezzo** (*mediatore*). Il coupon fa visitare il sito, e chi visita compra. Se confronti persone con le stesse visite, cancelli la strada attraverso cui il coupon lavora.
- **Effetto comune** (*collider*). Sia il coupon sia la spesa aumentano le visite. Fissandole crei un legame finto. È come guardare solo gli attori famosi: tra loro bellezza e talento sembrano nemici, perché per diventare famosi bastava uno dei due.

La regola pratica: correggi per ciò che viene **prima** del trattamento e lo influenza. Mai per ciò che viene dopo.

### Quattro strade

| Che cosa sai | Metodo | Ipotesi da difendere |
|---|---|---|
| Perché alcuni sono stati trattati, e hai quei dati | Correzione, *propensity score* | Non manca nessuna causa comune |
| Un gruppo è cambiato e uno simile no, e hai il prima e il dopo | Differenza delle differenze | Sarebbero cresciuti allo stesso modo |
| Il trattamento scatta oltre una soglia | Discontinuità | Nessuno sceglie da che parte stare |
| Qualcosa di casuale ha spinto verso il trattamento | Variabile strumentale | Quella spinta agisce *solo* attraverso il trattamento |

Le prime tre le costruisci adesso. La quarta è la più delicata: un esempio classico è un guasto alle email che, a caso, ha impedito ad alcuni di ricevere l'offerta.

### Il propensity score

Se le cause comuni sono molte e continue, non puoi creare un gruppo per ogni combinazione. Si riassumono in un numero solo: la probabilità che quella persona ricevesse il trattamento,

$$p(x) = P(T = 1 \mid X = x)$$

Poi si dà più peso alle sorprese. Chi aveva il 10% di probabilità di ricevere il coupon e l'ha ricevuto rappresenta altri nove come lui che non l'hanno avuto, quindi conta $1 / 0{,}1 = 10$.

## Scriviamo il codice

I dati sono simulati, per un motivo preciso: così **conosci la verità** e puoi vedere quando un metodo sbaglia. Con dati veri non succede mai.

### Passo 1: il confronto ingenuo

I clienti fedeli spendono 25 euro in più e ricevono il coupon tre volte e mezzo più spesso. Il coupon vale davvero 4 euro.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 40_000
loyal = rng.random(n) < 0.4                                      # loyal customers buy more anyway
coupon = rng.random(n) < np.where(loyal, 0.7, 0.2)               # and marketing sends them coupons
spend = 30 + 25 * loyal + 4 * coupon + rng.normal(0, 12, n)      # the truth: a coupon adds 4 euros

def difference(y, t): return y[t].mean() - y[~t].mean()

print(f"with a coupon {spend[coupon].mean():.1f}, without {spend[~coupon].mean():.1f}: "
      f"difference {difference(spend, coupon):.1f} euros")
by_lot = rng.random(n) < 0.5                                     # the same month, with a draw
spend_lot = 30 + 25 * loyal + 4 * by_lot + rng.normal(0, 12, n)
print(f"with an A/B test: {difference(spend_lot, by_lot):.1f}")
```
```text
with a coupon 51.4, without 34.9: difference 16.5 euros
with an A/B test: 4.0
```

Il confronto semplice dice 16,5: quattro volte la verità. Con 40.000 clienti è un numero molto preciso, e completamente sbagliato. L'A/B test trova 4.

### Passo 2: confrontare i simili con i simili

Dentro il gruppo dei fedeli, chi ha il coupon e chi non l'ha si somigliano. Calcoliamo la differenza in ogni gruppo e poi la media.

```python
def adjusted(y, t, group):
    """Compare like with like inside each group, then average the groups"""
    out = 0.0
    for g in np.unique(group):
        here = group == g; d = difference(y[here], t[here]); out += d * here.mean()
        print(f"  group {g}: {d:+.1f} euros, {here.mean():.0%} of customers")
    return out

print(f"adjusted: {adjusted(spend, coupon, loyal.astype(int)):.1f}")
```
```text
  group 0: +4.0 euros, 61% of customers
  group 1: +4.0 euros, 39% of customers
adjusted: 4.0
```

Bastava una variabile, quella giusta. Senza nessun modello.

### Passo 3: correggere troppo

"Abbiamo anche le visite al sito, mettiamole dentro." Ma le visite arrivano **dopo**, e dipendono sia dal coupon sia dalla spesa.

```python
visits = rng.poisson(np.clip(2 + 2 * coupon + 0.1 * spend, 0, None))   # a consequence
print("looking inside groups with the same number of visits:")
many = (visits > np.median(visits)).astype(int)
print(f"wrong adjustment: {adjusted(spend, coupon, 2 * loyal + many):.1f}")
```
```text
looking inside groups with the same number of visits:
  group 0: +1.7 euros, 47% of customers
  group 1: -0.4 euros, 13% of customers
  group 2: +2.7 euros, 13% of customers
  group 3: +1.5 euros, 26% of customers
wrong adjustment: 1.5
```

![Quattro stime dello stesso coupon](figures/naive.it.svg)

*Aggiungere una variabile ha peggiorato la stima. In un gruppo l'effetto sembra addirittura negativo.*

In un modello che **prevede**, una variabile in più di solito aiuta. In una stima **causale** può rovinare tutto. Per questo buttare ogni colonna dentro un modello e leggere i coefficienti non è causal inference.

### Passo 4: tante cause, un solo numero

Ora il coupon dipende dall'età e dalla spesa passata, che sono numeri continui. Stimiamo il propensity score e proviamo due metodi. Il secondo, che chiamiamo `twice_safe`, in letteratura è *doubly robust*: unisce una previsione e una correzione, e funziona se almeno una delle due è giusta.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

age = rng.uniform(18, 80, n); past = rng.gamma(2, 20, n)         # now the reasons are continuous
p_true = 1 / (1 + np.exp(-(-2.5 + 0.03 * age + 0.02 * past)))
t = rng.random(n) < p_true
y = 10 + 0.2 * age + 0.5 * past + 4 * t + rng.normal(0, 12, n)
X = np.c_[age, past]

p = LogisticRegression().fit(X / 50, t).predict_proba(X / 50)[:, 1]   # chance of a coupon
print(f"scores between {p.min():.2f} and {p.max():.2f}")

def weighted(y, t, p):
    """Whoever was unlikely to be where they are speaks for many: they get more weight"""
    a, b = t / p, ~t / (1 - p); return (a * y).sum() / a.sum() - (b * y).sum() / b.sum()

def twice_safe(y, t, p, X):
    """A prediction plus a correction: right if either the prediction or the score is right"""
    m1, m0 = (LinearRegression().fit(X[g], y[g]).predict(X) for g in (t, ~t))
    return np.mean(m1 - m0 + t * (y - m1) / p - ~t * (y - m0) / (1 - p))

print(f"plain {difference(y, t):.1f}, weighted {weighted(y, t, p):.1f}, "
      f"twice safe {twice_safe(y, t, p, X):.1f}")
p_age = LogisticRegression().fit(X[:, :1] / 50, t).predict_proba(X[:, :1] / 50)[:, 1]
print(f"if nobody wrote down past spending: {twice_safe(y, t, p_age, X[:, :1]):.1f}")
```
```text
scores between 0.12 and 0.99
plain 12.8, weighted 3.9, twice safe 4.0
if nobody wrote down past spending: 11.5
```

![Dove i due gruppi si sovrappongono](figures/overlap.it.svg)

*Oltre il 90% quasi nessuno è rimasto senza coupon: lì non c'è con chi confrontare.*

Tutti e due i metodi tornano a 4. Prima di fidarti guarda sempre la **sovrapposizione**: se in una zona ci sono solo trattati, il metodo inventa. Una scelta onesta è togliere quelle persone e dire che la stima non le riguarda.

L'ultima riga è la più importante della lezione. Se nessuno avesse registrato la spesa passata, il metodo più raffinato direbbe 11,5, con la stessa sicurezza. **Nessun calcolo può accorgersi di una causa che manca.**

### Passo 5: prima e dopo, qui e là

Una nuova app arriva solo nei negozi del nord. Vale 7. Le vendite però crescono ovunque, e il nord vendeva già di più.

```python
months = np.arange(12); start = 6
north = 100 + 2 * months + rng.normal(0, 0.5, 12) + 7 * (months >= start)    # new app in the north
south = 80 + 2 * months + rng.normal(0, 0.5, 12)                             # growing as well
before, after = months < start, months >= start
print(f"north, after minus before: {north[after].mean() - north[before].mean():.1f}")
print(f"north minus south, after:  {north[after].mean() - south[after].mean():.1f}")
gap = north - south
print(f"difference of differences: {gap[after].mean() - gap[before].mean():.1f}")
print(f"check, inside the months before: {gap[3:6].mean() - gap[:3].mean():+.1f}")
```
```text
north, after minus before: 19.0
north minus south, after:  27.5
difference of differences: 7.6
check, inside the months before: -0.1
```

![La differenza delle differenze](figures/twolines.it.svg)

*La linea tratteggiata è il nord senza app, ricostruito con l'andamento del sud.*

I due confronti facili sbagliano di molto: 19 e 27,5. La differenza delle differenze toglie sia la crescita comune sia lo svantaggio di partenza, e dà 7,6. L'ultima riga è il controllo: nei mesi precedenti la distanza tra le due zone era costante. Se non lo fosse stata, il metodo non andava usato.

### Passo 6: la soglia

Da 60 punti fedeltà in su la consegna è gratis. Chi ha 59 punti e chi ne ha 60 sono praticamente la stessa persona, tranne per la consegna.

```python
points = rng.uniform(0, 100, 8000)                               # from 60 points on: free delivery
free = points >= 60
orders = 2 + 0.05 * points + 1.5 * free + rng.normal(0, 1.5, 8000)

def jump(x, y, cut, width):
    """Two lines, one on each side of the cut. How far apart are they exactly there?"""
    near = np.abs(x - cut) < width; a, b = near & (x < cut), near & (x >= cut)
    left, right = (np.polyfit(x[s] - cut, y[s], 1)[1] for s in (a, b)); return right - left

print(f"everyone: {difference(orders, free):.1f}")
print("near the cut:", {w: f"{jump(points, orders, 60, w):.1f}" for w in (5, 10, 20)})
print("cuts that do not exist:", {c: f"{jump(points, orders, c, 10):.1f}" for c in (30, 45, 80)})
```
```text
everyone: 4.0
near the cut: {5: '1.5', 10: '1.6', 20: '1.5'}
cuts that do not exist: {30: '0.1', 45: '-0.0', 80: '-0.2'}
```

![Il salto alla soglia](figures/cut.it.svg)

*Il confronto tra tutti dice 4. Il salto alla soglia, quello vero, è 1,5.*

Due controlli rendono credibile il risultato: non cambia allargando la finestra, e a soglie inventate non si vede alcun salto. Attenzione però a **chi** riguarda: persone con circa 60 punti. Di chi ne ha 10 non sappiamo nulla.

### Passo 7: su chi funziona?

Ultima domanda, forse la più utile. Questa volta c'è un esperimento vero, ma l'effetto varia: 9 euro per i giovani, niente per gli altri, qualcosa in meno per chi spende già molto. Il coupon costa 2 euro. Alleniamo due modelli, uno su chi l'ha ricevuto e uno su chi no: la differenza tra le due previsioni è l'effetto stimato su ognuno.

```python
from sklearn.ensemble import GradientBoostingRegressor

m = 12_000; age = rng.uniform(18, 80, m); past = rng.gamma(2, 20, m); Z = np.c_[age, past]
t = rng.random(m) < 0.5                                          # a real experiment
gain = np.where(age < 35, 9.0, 0.0) - 3.0 * (past > 60)          # it works on the young only
bought = 10 + 0.5 * past + gain * t + rng.normal(0, 10, m)
tr, te = slice(0, 8000), slice(8000, None)
fit = lambda g: GradientBoostingRegressor(max_depth=2, n_estimators=80, random_state=0).fit(
    Z[tr][g], bought[tr][g])
guess = fit(t[tr]).predict(Z[te]) - fit(~t[tr]).predict(Z[te])   # with minus without

def profit(send, price=2.0): return np.where(send, gain[te] - price, 0).sum()

best = guess > 2.0; most = past[te] >= np.quantile(past[te], 1 - best.mean())
for name, send in (("everyone", np.full(4000, True)), ("those who spend most", most),
                   ("those it changes", best)):
    print(f"coupon to {name:21} {send.mean():4.0%} of people, {profit(send):+8,.0f} euros")
```
```text
coupon to everyone              100% of people,     -677 euros
coupon to those who spend most   29% of people,   -2,044 euros
coupon to those it changes       29% of people,   +6,758 euros
```

![Quattro tipi di cliente](figures/four.it.svg)

*Un modello che prevede chi comprerà non distingue la prima colonna dalla seconda.*

Mandarlo a tutti fa perdere soldi. Mandarlo ai clienti migliori, come faceva il marketing, ne fa perdere ancora di più: comprerebbero comunque. Scegliendo in base all'effetto, con lo stesso numero di coupon, si guadagnano quasi 7.000 euro. Questi modelli si chiamano di **uplift**.

Per eseguirlo: `python learn.py run 48`.

## In produzione

### Il procedimento, in cinque passi

1. **Scrivi la domanda come un esperimento.** Chi, che cosa, rispetto a che cosa, misurato quando? Se non sai descrivere l'A/B test che faresti, la domanda non è chiara.
2. **Disegna le frecce** con chi conosce il processo. Chi ha deciso il trattamento, guardando quali dati?
3. **Scegli il metodo** e scrivi l'ipotesi in una frase comprensibile anche a chi non è statistico.
4. **Stima, con un intervallo.** Il modo più semplice è il bootstrap: ripeti tutto il calcolo su clienti ripescati a caso.
5. **Prova a smentirti.** È la parte che convince.

### Prove di smentita

| Prova | Che cosa fai | Che cosa speri |
|---|---|---|
| Trattamento finto | Assegni il coupon a caso nei dati | Effetto zero |
| Risultato impossibile | Misuri l'effetto sulla spesa *dell'anno prima* | Effetto zero |
| Causa nascosta | Aggiungi una variabile inventata, sempre più forte | L'effetto regge finché non diventa inverosimile |
| Altro periodo, altra soglia | Ripeti dove non è successo nulla | Effetto zero |

La seconda è la più potente: un coupon di marzo non può cambiare la spesa di gennaio. Se il tuo metodo dice di sì, i gruppi erano diversi in partenza.

### Una libreria

```python
from dowhy import CausalModel

model = CausalModel(
    data=customers, treatment="coupon", outcome="spend",
    common_causes=["age", "past_spend", "loyal"],      # decided with marketing, not by an algorithm
)
question = model.identify_effect(proceed_when_unidentifiable=False)
effect = model.estimate_effect(question, method_name="backdoor.propensity_score_weighting")
print(effect.value)

for test in ("placebo_treatment_refuter", "random_common_cause", "data_subset_refuter"):
    print(model.refute_estimate(question, effect, method_name=test))
```

Per gli effetti che cambiano da persona a persona ci sono EconML e CausalML. Fanno i conti, non le ipotesi.

### Dove serve nel machine learning

- **Raccomandazioni.** Un video cliccato perché stava in cima non è per forza interessante. La posizione è una causa comune, e si corregge con gli stessi pesi $1/p$.
- **Offline evaluation.** Quanto avrebbe reso la nuova politica, usando i dati raccolti con la vecchia? È lo stesso calcolo, e richiede di aver salvato le probabilità con cui si sceglieva.
- **Dopo un rilascio.** "Da quando c'è il modello nuovo le vendite sono salite." E dicembre è arrivato nella stessa settimana.
- **Modelli che agiscono.** Se una banca nega un prestito, non saprà mai se sarebbe stato restituito. I dati futuri sono scelti dal modello di oggi.

### Come lo racconti

Non "l'effetto è 4 euro", ma: *"Stimiamo tra 3,2 e 4,8 euro. Il risultato dipende dal fatto che il marketing scegliesse solo in base a età e spesa. Ce lo ha confermato Carla. Se esistesse un altro criterio forte quanto l'età, l'effetto potrebbe scendere a 2. Per esserne sicuri proponiamo un test di due settimane sul 5% dei clienti."*

L'ultima frase è spesso la decisione migliore: la causal inference serve anche a scegliere **quale** esperimento vale la pena fare.

## Errori tipici

- **Leggere i coefficienti come cause.** L'importanza di una variabile in un modello, o il suo valore SHAP, dice quanto serve a prevedere. Non che cosa succede se la cambi.
- **Selezionare dopo.** "Guardiamo solo chi ha aperto l'email." Chi apre è già diverso, e hai appena scelto in base a una conseguenza.
- **Pesi enormi.** Una persona con $p = 0{,}001$ conta come mille. Taglia i pesi estremi, o togli chi non ha confronto, e dichiaralo.
- **Una sola coppia di zone.** Con un nord e un sud, qualunque evento locale sembra l'effetto. Più zone e più periodi rendono il risultato più solido.
- **La soglia che si può aggirare.** Se i clienti sanno che a 60 punti c'è un premio, ordinano una penna per arrivarci. Controlla se subito sopra la soglia c'è un affollamento sospetto.
- **Cercare il metodo che dà il numero desiderato.** Con dieci varianti una dirà di sì. Scrivi il piano prima di guardare i risultati.
- **Trasferire il risultato altrove.** Un effetto misurato sui trentenni di Milano in dicembre vale per loro, in dicembre.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Trattamento | L'azione di cui si vuole misurare l'effetto |
| Controfattuale | Quello che sarebbe successo senza l'azione |
| Confounder | Una causa comune del trattamento e del risultato |
| Mediatore | Una tappa tra il trattamento e il risultato |
| Collider | Un effetto comune: fissarlo crea legami finti |
| Propensity score | La probabilità di ricevere il trattamento |
| Sovrapposizione | Ogni tipo di persona compare in entrambi i gruppi |
| Doubly robust | Un metodo giusto se è giusto almeno uno dei suoi due modelli |
| Differenza delle differenze | Il cambiamento qui meno il cambiamento là |
| Discontinuità | Il salto misurato attorno a una soglia |
| Uplift | L'effetto del trattamento su una singola persona |

## Esercizio: Stimare un effetto senza esperimento

Scrivi i metodi che separano l'effetto vero dalle differenze di partenza.

- **`adjust`** confronta trattati e non trattati dentro ogni gruppo e fa la media pesata sulle persone. *Suggerimento: se in un gruppo manca uno dei due, saltalo e restituisci anche la quota di persone escluse.*
- **`ipw`** usa i pesi del propensity score, tagliando quelli estremi. *Suggerimento: limita `p` tra `clip` e `1 - clip`, poi dividi ogni somma per la somma dei suoi pesi.*
- **`did`** calcola la differenza delle differenze.
- **`rdd`** misura il salto a una soglia con due rette. *Suggerimento: centra x sulla soglia, così il salto è la differenza tra le due intercette.*
- **`to_adjust`** legge un disegno di frecce e dice quali variabili sono cause comuni, dirette o attraverso altre variabili. *Suggerimento: cerca gli antenati del trattamento che raggiungono il risultato senza passare dal trattamento.*
- **`uplift_profit`** calcola il guadagno se il coupon va a chi ha un effetto stimato superiore al suo costo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 48
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Un intervallo.** Calcola con il bootstrap l'incertezza di `twice_safe` nel passo 4. *Suggerimento: 200 volte, ripesca le righe con `rng.integers(0, n, n)` e rifai tutto, propensity score compreso.*
2. **La causa nascosta.** Nel passo 4 aggiungi una variabile che influenza coupon e spesa, ma non darla al metodo. Quanto dev'essere forte per dimezzare l'effetto stimato? *Suggerimento: moltiplica il suo peso per 0,5, 1, 2 e traccia la curva.*
3. **Tendenze diverse.** Nel passo 5 fai crescere il nord di 2,5 al mese e il sud di 2. Che cosa dice il controllo sui mesi precedenti? Quanto sbaglia la stima? *Suggerimento: guarda la distanza mese per mese, non solo la media.*
4. **Un caso vero.** Trova nei giornali un titolo del tipo "chi fa X vive più a lungo". *Suggerimento: disegna le frecce, elenca tre cause comuni e scrivi quale dato servirebbe per ognuna.*

**Hai finito quando** hai stimato un effetto su dati non sperimentali, hai un disegno delle frecce discusso con chi conosce il processo, un intervallo, almeno due prove di smentita, e una frase che dice in quali condizioni il risultato sarebbe falso.

## Mettiti alla prova

**1. Chi riceve il coupon spende 16,5 euro in più. Che cosa puoi concludere?**

- **A.** Il coupon vale 16,5 euro
- **B.** Il coupon non serve
- **C.** Ancora niente: prima devi sapere chi lo ha ricevuto e perché

<details>
<summary>Risposta</summary>

**C.** Il marketing lo mandava ai clienti fedeli, che spendono di più comunque. L'effetto vero era di 4 euro.

</details>

**2. Quale variabile NON va usata per correggere il confronto?**

- **A.** Le visite al sito dopo aver ricevuto il coupon
- **B.** L'età del cliente
- **C.** La spesa dell'anno prima

<details>
<summary>Risposta</summary>

**A.** Le visite sono una conseguenza del coupon. Bloccarle cancella una parte dell'effetto, o crea un legame che non c'è.

</details>

**3. Che cosa deve essere vero perché la differenza delle differenze funzioni?**

- **A.** Le due zone devono avere le stesse vendite
- **B.** Senza il cambiamento, le due zone sarebbero cresciute allo stesso modo
- **C.** Il cambiamento deve essere grande

<details>
<summary>Risposta</summary>

**B.** I livelli possono essere diversi, gli andamenti no. Si controlla sui mesi precedenti, ma non si può mai dimostrare del tutto.

</details>

**4. Hai corretto per tutte le variabili che possiedi. L'effetto stimato è quello vero?**

- **A.** Sì, se il modello è abbastanza potente
- **B.** Solo se non manca nessuna causa comune importante, e i dati non possono dirtelo
- **C.** Sì, se i clienti sono almeno 10.000

<details>
<summary>Risposta</summary>

**B.** Più dati rendono più preciso un numero sbagliato. Serve conoscere come sono state prese le decisioni.

</details>

**5. Hai un budget per 1.000 coupon. A chi li mandi?**

- **A.** A chi ha più probabilità di comprare
- **B.** A chi compra di più da sempre
- **C.** A chi cambia comportamento grazie al coupon

<details>
<summary>Risposta</summary>

**C.** Chi compra comunque riceve solo uno sconto. È la differenza tra prevedere un acquisto e prevedere un effetto.

</details>

## Per approfondire

- [Causal inference for the brave and true (free book)](https://matheusfacure.github.io/python-causality-handbook/landing-page.html)
- [DoWhy: causal inference in Python](https://www.pywhy.org/dowhy/)
- [The Effect, by Nick Huntington-Klein (free book)](https://theeffectbook.net/)

---

[← 47. A/B test: il modello nuovo serve davvero?](../47-ab-testing/README.it.md) &nbsp;·&nbsp; [49. Drift: accorgersi che il mondo è cambiato →](../49-drift-monitoring/README.it.md)
