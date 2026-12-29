[ML Engineer from scratch](../../../README.it.md) / [Valutare bene un modello](../README.it.md)

# Spiegare un modello: valori di Shapley, equità e regole

Una banca dice no a Marco e Marco chiede perché. Costruisci da zero i valori di Shapley, trovi che cosa cambierebbe la risposta e controlli se il modello tratta allo stesso modo gruppi diversi.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/03-evaluating-a-model-properly/22-explainability-fairness/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/explainability-fairness)

## A cosa serve

Marco chiede un prestito. Il modello della banca stima una probabilità di rimborso del 60%, la soglia è 75% e la risposta è no. Marco chiede: "Perché?"

"Lo dice il modello" non è una risposta accettabile, e non solo per educazione. Senza sapere perché:

- **Marco** non sa che cosa cambiare per ottenere un sì;
- **chi lavora in banca** non può accorgersi di un errore evidente;
- **tu** non sai se il modello ha imparato qualcosa di sensato o una scorciatoia sbagliata;
- **la legge**, per il credito e per altre decisioni importanti, chiede di poter dare spiegazioni.

Con una regressione logistica bastava guardare i pesi. Un gradient boosting è fatto di decine di alberi, e nessuno può leggerli tutti. Servono strumenti che spieghino il modello dall'esterno, guardando come risponde.

In questa lezione ne costruisci tre: uno per il modello intero, uno per il singolo caso, uno per dire che cosa cambierebbe la decisione. Poi usi lo stesso modello per una domanda più scomoda: tratta tutti allo stesso modo?

## Come funziona

### Due domande diverse

"Che cosa conta per il modello?" è una domanda **globale**: riguarda tutti i clienti. "Perché no a Marco?" è una domanda **locale**: riguarda uno solo. Una feature può contare molto in generale e niente per Marco, perciò servono strumenti diversi.

Per la domanda globale conosci già la **permutation importance**: mescoli una colonna e guardi quanto peggiora il modello. Dice *quanto* conta una colonna, ma non *in che direzione*.

### Cambiare una colonna e guardare

Prendi 300 clienti veri. Fai finta che tutti abbiano zero pagamenti in ritardo e chiedi le previsioni al modello. Poi fai finta che ne abbiano uno, due, tre.

![Partial dependence dei pagamenti in ritardo](figures/dependence.it.svg)

*Ogni linea grigia è una persona, a cui cambia solo quella colonna.*

La media delle linee si chiama **partial dependence**:

$$
\text{PD}(v) = \frac{1}{n}\sum_{i=1}^{n} f(\text{persona}_i \text{ con la colonna} = v)
$$

$f$ è il modello, $n$ il numero di persone e $v$ il valore che imponiamo. Le linee singole si chiamano **ICE**, *Individual Conditional Expectation*. Guardale sempre: se una metà sale e l'altra scende, la media è piatta e sembra che la colonna non conti.

### Dividere il merito

Per Marco serve altro. Il cliente tipico ha una previsione di 0,75, Marco di 0,60. Quanta parte della differenza viene dal reddito, quanta dai ritardi?

Un problema identico: un negozio incassa 50 da solo. Con Ada incassa 80, con Bruno 60, con tutti e due 110. Quanto merito va a ciascuno?

Dipende da chi arriva prima, perché insieme rendono più della somma. Allora prova **tutti gli ordini di arrivo** e fai la media.

![Due ordini di arrivo](figures/orders.it.svg)

*Ada aggiunge 30 se arriva prima e 50 se arriva dopo. In media 40.*

Controlla: $50 + 40 + 20 = 110$. Il merito diviso così torna sempre al totale. Lo ha dimostrato Lloyd Shapley nel 1953, e questi numeri si chiamano **valori di Shapley**.

### Dal negozio al modello

Al posto delle persone ci sono le feature, al posto dell'incasso la previsione. Resta un problema: che cosa vuol dire che il reddito "non è ancora arrivato"? Il modello lo vuole comunque.

La soluzione è usare i valori di 100 clienti presi a caso, lo **sfondo**, e fare la media delle previsioni:

$$
v(S) = \text{media di } f(\text{feature di Marco in } S,\ \text{le altre dallo sfondo})
$$

$S$ è l'insieme delle feature già arrivate. Con $S$ vuoto ottieni la previsione media, con tutte ottieni quella di Marco. Il valore di Shapley della feature $j$ è la media di quanto aggiunge arrivando:

$$
\phi_j = \sum_{S \not\ni j} \frac{|S|!\,(n-|S|-1)!}{n!}\,\bigl(v(S \cup \{j\}) - v(S)\bigr)
$$

Non farti spaventare. La parentesi è "quanto cambia la previsione aggiungendo $j$". La frazione è la quota di ordini in cui, prima di $j$, sono arrivate proprio le feature di $S$. $|S|$ è quante sono, $n$ quante sono in tutto, e il punto esclamativo è il **fattoriale**: $3! = 3 \cdot 2 \cdot 1 = 6$.

### "Quanto manca al sì?"

A Marco i valori di Shapley dicono che cosa ha pesato, ma lui vuole sapere che cosa fare. Per questo c'è il **controfattuale**: il cambiamento più piccolo che ribalta la decisione. "Con un reddito più alto di 800 euro la risposta sarebbe stata sì."

Deve essere anche realistico. "Dovresti avere dieci anni di meno" è un controfattuale valido per il modello e inutile per una persona.

### Equo in che senso?

Dividi i clienti in due gruppi, A e B: può essere il genere, l'età, la provenienza. Il modello è equo? Ci sono più definizioni ragionevoli.

| Criterio | Che cosa deve essere uguale tra i gruppi |
|---|---|
| **Demographic parity** | La quota di approvati |
| **Equal opportunity** | La quota di approvati tra chi ripagherebbe davvero |
| **Predictive parity** | La quota di chi ripaga tra gli approvati |

Sembrano dire la stessa cosa, ma quando i gruppi hanno tassi di rimborso diversi **non si possono rispettare tutte insieme**, salvo casi particolari. È dimostrato matematicamente. Quale scegliere non è una domanda tecnica: è una decisione di chi risponde del sistema, e tu devi mettere i numeri sul tavolo.

### "Tanto il gruppo non glielo do"

È l'idea più comune, e non basta.

![I proxy](figures/proxy.it.svg)

*Il modello non vede il gruppo, ma lo può intuire.*

Una colonna che porta con sé l'informazione di un'altra si chiama **proxy**. Il CAP è l'esempio classico: in molte città dice parecchio sulla provenienza e sul reddito di chi ci abita. Per accorgerti del problema il gruppo ti serve, non per addestrare ma per **controllare**.

## Scriviamo il codice

### Passo 1: i dati e il modello

Dodicimila prestiti inventati. Il gruppo B ha in media redditi più bassi e lavori più recenti, e l'85% delle persone vive nella zona del proprio gruppo. Il rimborso dipende da reddito, debiti, ritardi e anni di lavoro: **la zona non c'entra niente**. `debt` è la quota di reddito già impegnata in altre rate.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
N = 12_000
group = rng.choice(["A", "B"], N, p=[.65, .35])             # we know it, the model will not
b = group == "B"
people = pd.DataFrame({
    "income": rng.gamma(9, 260, N) * np.where(b, .82, 1),   # euros per month
    "debt": rng.beta(2, 5, N),                              # share of income already owed
    "late": rng.poisson(.7, N),                             # late payments last year
    "years_job": rng.gamma(2, 3, N) * np.where(b, .8, 1),
    "area": np.where(rng.random(N) < .85, b, ~b).astype(int)}).round(2)     # 85% live apart
risk = (-1.6 - .0009 * (people["income"] - 2200) + 3.5 * (people["debt"] - .28)
        + .7 * people["late"] - .06 * people["years_job"])
repaid = (rng.random(N) > 1 / (1 + np.exp(-risk))).astype(int)

train, test = slice(0, 8000), slice(8000, N)
model = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=0)
model.fit(people[train], repaid[train])
chance = lambda rows: model.predict_proba(rows)[:, 1]       # probability of repaying
p = chance(people[test])
print(f"repay: {repaid.mean():.0%}   AUC {roc_auc_score(repaid[test], p):.3f}")
marco = people[test].iloc[[13]]
print(marco.to_string(index=False), f"  -> {chance(marco)[0]:.2f}")
```
```text
repay: 77%   AUC 0.773
 income  debt  late  years_job  area
1510.15  0.08     2       2.17     1   -> 0.60
```

Il modello ha un AUC di 0,77, un valore plausibile per il credito. Marco guadagna 1.510 euro, ha pochi debiti, due ritardi, un lavoro da circa due anni e vive nella zona 1. Il modello gli dà 0,60.

### Passo 2: partial dependence

`assign` crea una copia della tabella con una colonna cambiata per tutti.

```python
def dependence(column, values, rows):
    """The same people, with one column changed: one curve each, and their average."""
    curves = np.array([chance(rows.assign(**{column: v})) for v in values]).T
    return curves, curves.mean(0)

some = people[test].head(300)
values = [0, 1, 2, 3, 5]
curves, average = dependence("late", values, some)
for v, a in zip(values, average):
    print(f"{v} late payments: {a:.2f}  " + "#" * round(a * 40))
```
```text
0 late payments: 0.86  ##################################
1 late payments: 0.74  ##############################
2 late payments: 0.64  #########################
3 late payments: 0.44  ##################
5 late payments: 0.40  ################
```

Da 0 a 3 ritardi la probabilità media di rimborso scende da 0,86 a 0,44. Poi quasi si ferma: nei dati i clienti con più di 3 ritardi sono pochi, e un albero non sa distinguere ciò che ha visto raramente.

È anche un controllo di buon senso. Se la curva salisse, cioè più ritardi e più fiducia, avresti trovato un errore nei dati.

### Passo 3: Shapley a mano

Aggiungiamo Carla, che non porta niente. `permutations` elenca tutti gli ordini possibili: con tre persone sono 6.

```python
from itertools import permutations

worth = {(): 50, ("ada",): 80, ("bruno",): 60, ("carla",): 50,          # what each team earns
         ("ada", "bruno"): 110, ("ada", "carla"): 80, ("bruno", "carla"): 60,
         ("ada", "bruno", "carla"): 110}

def shares(players, value):
    out, orders = dict.fromkeys(players, 0), list(permutations(players))
    for order in orders:                                    # they enter the room one by one
        inside = []
        for who in order:
            before = value[tuple(sorted(inside))]
            inside.append(who)
            out[who] += (value[tuple(sorted(inside))] - before) / len(orders)
    return out

for name, share in shares(["ada", "bruno", "carla"], worth).items():
    print(f"{name:6} {share:.0f}")
```
```text
ada    40
bruno  20
carla  0
```

Ada 40, Bruno 20, Carla 0. Chi non cambia mai il risultato riceve zero, e la somma con i 50 di partenza dà 110.

### Passo 4: perché no a Marco

La formula di prima, scritta in codice. `v` contiene la previsione media per ognuno dei 32 gruppi possibili di 5 feature.

```python
from itertools import combinations
from math import factorial

background = people[train].sample(100, random_state=0)      # 100 typical customers
columns = list(people)

def value(person, known):
    """Average prediction if we know only some columns: the rest comes from the background."""
    rows = background.copy()
    for c in known:
        rows[c] = person[c].iloc[0]
    return chance(rows).mean()

def shapley(person):
    n, phi = len(columns), {}
    v = {s: value(person, s) for k in range(n + 1) for s in combinations(columns, k)}
    for c in columns:
        others = [x for x in columns if x != c]
        phi[c] = sum(factorial(k) * factorial(n - k - 1) / factorial(n)
                     * (v[tuple(x for x in columns if x in s or x == c)] - v[s])
                     for k in range(n) for s in combinations(others, k))
    return v[()], phi

start, phi = shapley(marco)
print(f"typical customer {start:+.3f}")
for c, w in sorted(phi.items(), key=lambda t: -abs(t[1])):
    print(f"{c:10} = {marco[c].iloc[0]:8.2f}   {w:+.3f}")
print(f"total {start + sum(phi.values()):.3f}   prediction {chance(marco)[0]:.3f}")
```
```text
typical customer +0.752
debt       =     0.08   +0.160
late       =     2.00   -0.131
income     =  1510.15   -0.124
years_job  =     2.17   -0.050
area       =     1.00   -0.002
total 0.604   prediction 0.604
```

![Dal cliente tipico a Marco](figures/waterfall.it.svg)

*Verde: alza la previsione. Rosso: la abbassa.*

I pochi debiti giocano a favore di Marco, +0,16. I due ritardi e il reddito basso pesano contro, −0,13 e −0,12. Partendo da 0,752 e sommando tutto si arriva a 0,604, esattamente la previsione.

Ora la risposta alla domanda c'è: "Ha pesato soprattutto che nell'ultimo anno ci sono stati due pagamenti in ritardo, e che il reddito è più basso della media."

Con 5 feature i gruppi sono 32, con 30 sarebbero più di un miliardo. Per questo nella pratica si usano scorciatoie: si prova un campione di ordini, oppure, per i modelli ad alberi, si sfrutta la struttura degli alberi e si fa un calcolo esatto e veloce.

### Passo 5: dal singolo al modello

Se calcoli i valori di Shapley di molti clienti e fai la media senza guardare il segno, ottieni di nuovo un'importanza globale.

```python
many = [shapley(people[test].iloc[[i]])[1] for i in range(150)]
table = pd.DataFrame(many)
print("average weight, ignoring the sign:")
print(table.abs().mean().sort_values(ascending=False).round(3).to_string())
```
```text
average weight, ignoring the sign:
late         0.080
income       0.078
debt         0.076
years_job    0.027
area         0.001
```

![Peso medio delle feature](figures/overall.it.svg)

*La zona vale quasi zero, com'è giusto: non influisce sul rimborso.*

Ritardi, reddito e debiti contano più o meno uguale. Il modello ha capito da solo che la zona non aggiunge niente.

### Passo 6: che cosa cambierebbe la risposta

Proviamo i cambiamenti possibili, prima uno alla volta e poi a coppie, e teniamo quelli che portano Marco sopra la soglia.

```python
LIMIT = .75                                                 # below this, no loan
moves = {"debt": [-.05, -.1, -.15, -.2, -.3], "late": [-1, -2, -3], "income": [200, 400, 800]}

def what_would_change(person):
    """The changes that turn a no into a yes, one column or two at a time."""
    found = []
    single = [((c, m),) for c in moves for m in moves[c]]
    double = [(a[0], b[0]) for a, b in combinations(single, 2) if a[0][0] != b[0][0]]
    for change in single + double:
        new = person.copy()
        for c, m in change:
            new[c] = max(person[c].iloc[0] + m, 0)
        if chance(new)[0] >= LIMIT:
            found.append((len(change), change, chance(new)[0]))
    return found

for n, change, result in what_would_change(marco)[:4]:
    print(", ".join(f"{c} {m:+}" for c, m in change), f"-> {result:.2f}")
```
```text
late -2 -> 0.89
late -3 -> 0.89
income +800 -> 0.78
debt -0.05, late -2 -> 0.89
```

Con zero ritardi Marco arriverebbe a 0,89; con 800 euro in più al mese a 0,78. (Marco ha due ritardi, quindi "−3" si ferma a zero e dà lo stesso risultato.) Ridurre i debiti da solo non basta, perché sono già bassi.

Il consiglio utile è uno solo: i ritardi dell'ultimo anno, tra qualche mese, non conteranno più. "Riprova a settembre, pagando puntualmente" è una risposta che una persona può usare.

### Passo 7: due gruppi

Ora la domanda scomoda. Confrontiamo i due gruppi con e senza la colonna della zona.

```python
g, y = group[test], repaid[test]

def by_group(approved):
    for name in "AB":
        m = g == name
        print(f"  group {name}: approved {approved[m].mean():.0%}, "
              f"approved among those who repay {approved[m & (y == 1)].mean():.0%}, "
              f"repaid among the approved {y[m & approved].mean():.0%}")

print("with the area:")
by_group(p >= LIMIT)
no_area = people.drop(columns="area")
blind = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=0)
q = blind.fit(no_area[train], repaid[train]).predict_proba(no_area[test])[:, 1]
print("without the area:")
by_group(q >= LIMIT)
```
```text
with the area:
  group A: approved 69%, approved among those who repay 78%, repaid among the approved 89%
  group B: approved 57%, approved among those who repay 67%, repaid among the approved 88%
without the area:
  group A: approved 69%, approved among those who repay 78%, repaid among the approved 89%
  group B: approved 57%, approved among those who repay 68%, repaid among the approved 87%
```

![I due gruppi a confronto](figures/groups.it.svg)

*Il modello senza la zona, con la stessa soglia per tutti.*

Il gruppo A viene approvato nel 69% dei casi, il B nel 57%. Il numero più importante è il secondo: **tra le persone che avrebbero ripagato**, A riceve un sì nel 78% dei casi e B nel 68%. Un buon pagatore del gruppo B ha dieci punti di probabilità in meno.

Togliere la zona non cambia quasi niente, perché la differenza passa da reddito e anni di lavoro. Quelle colonne sono utili davvero per prevedere il rimborso, quindi eliminarle peggiorerebbe il modello per tutti.

### Passo 8: quanto costa cambiare

Una correzione possibile è abbassare la soglia per il gruppo B, finché i buoni pagatori dei due gruppi hanno la stessa probabilità di un sì. Ogni prestito ripagato rende 100 euro, ognuno perso ne costa 400.

```python
def profit(approved):                                       # +100 if repaid, -400 if not
    return (approved * np.where(y == 1, 100, -400)).sum()

goal = (q >= LIMIT)[(g == "A") & (y == 1)].mean()           # the treatment group A gets
limit_b = np.quantile(q[(g == "B") & (y == 1)], 1 - goal)
fair = q >= np.where(g == "B", limit_b, LIMIT)
print(f"threshold for B: {limit_b:.2f} instead of {LIMIT}")
by_group(fair)
print(f"profit with one threshold {profit(q >= LIMIT):,}   with two {profit(fair):,}")
```
```text
threshold for B: 0.69 instead of 0.75
  group A: approved 69%, approved among those who repay 78%, repaid among the approved 89%
  group B: approved 68%, approved among those who repay 78%, repaid among the approved 85%
profit with one threshold 111,100   with two 103,800
```

Con la soglia di B a 0,69 i buoni pagatori dei due gruppi vengono approvati allo stesso modo, il 78%. Il profitto scende da 111.100 a 103.800 euro, circa il 7%. E la predictive parity si allontana: tra gli approvati di B ripaga l'85%, contro l'89% di A. Hai sistemato un criterio e ne hai peggiorato un altro, come diceva la teoria.

**Attenzione:** usare una soglia diversa a seconda del gruppo può essere a sua volta una discriminazione vietata dalla legge. Qui serve a misurare quanto costa l'equità, non è una ricetta da mettere in produzione. Spesso la strada migliore è un'altra: raccogliere informazioni più adatte a riconoscere i buoni pagatori del gruppo B, come la regolarità con cui pagano l'affitto.

Per eseguirlo: `python learn.py run 22`.

## In produzione

### SHAP

**SHAP** è la libreria più usata per i valori di Shapley. Per i modelli ad alberi ha un algoritmo apposta, `TreeExplainer`, esatto e veloce:

```python
import shap

explainer = shap.TreeExplainer(model, background, model_output="probability")
values = explainer(people[test].head(500))

shap.plots.waterfall(values[13])                            # one customer: Marco
shap.plots.beeswarm(values)                                 # everybody, one dot per customer
```

Se non passi lo sfondo e `model_output="probability"`, per la classificazione SHAP lavora sui **log-odds**, i numeri che entrano nella sigmoide. Le somme tornano lo stesso, ma "+0,8" non vuol dire "+80 punti". È l'errore di lettura più comune.

Il grafico *beeswarm* mostra un puntino per cliente e colora i valori alti e bassi: si vede insieme quanto conta una feature e in che direzione.

### Partial dependence già pronta

scikit-learn disegna le linee singole e la media con una riga:

```python
from sklearn.inspection import PartialDependenceDisplay

PartialDependenceDisplay.from_estimator(model, people[test], ["late", "income"], kind="both")
```

### Misurare i gruppi

**Fairlearn** calcola le metriche per ogni gruppo e la differenza tra loro:

```python
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate

table = MetricFrame(metrics={"approved": selection_rate, "good payers approved": true_positive_rate},
                    y_true=repaid[test], y_pred=approved, sensitive_features=group[test])
print(table.by_group)
print(table.difference())
```

Un gruppo piccolo dà numeri ballerini. Con 40 persone, tre casi in più spostano la percentuale di 7 punti: riporta sempre anche quante sono, e un intervallo di confidenza come nella lezione di statistica.

### Che cosa dice la legge in Europa

Una panoramica per orientarti, aggiornata a dicembre 2026. **Non è un parere legale.**

- **GDPR.** Una decisione importante presa in modo del tutto automatico dà diritto a informazioni sulla logica usata e a un intervento umano.
- **AI Act.** Valutare se una persona merita credito è un uso **ad alto rischio**, come selezionare candidati per un lavoro. Servono documentazione, controllo umano, dati curati, registri. Per questi usi gli obblighi principali partono dal 2 dicembre 2027. Il riconoscimento delle frodi finanziarie è escluso da questa voce.
- **Credito ai consumatori.** La direttiva europea 2023/2225, che si applica dal 20 novembre 2026, prevede l'intervento umano quando il merito di credito è valutato in automatico.

Il tuo contributo è tecnico ma decisivo: salvare per ogni decisione la versione del modello, i dati usati e la spiegazione. Se un cliente fa reclamo dopo un anno, senza quei dati non puoi ricostruire niente.

### La scheda del modello

Una pagina, scritta prima di andare online, la **model card**: a che cosa serve e a che cosa **non** deve servire, su quali dati è stato addestrato, le metriche complessive e per gruppo, i limiti conosciuti, chi ne risponde. È il documento che ti chiederanno per primo, e scriverlo fa emergere le domande scomode finché c'è tempo.

### Serve davvero un modello complicato?

Prima di spiegare un modello difficile, prova quanto perdi con uno leggibile. Sui dati di questa lezione una regressione logistica arriva a un AUC di 0,783, **meglio** dello 0,773 del gradient boosting, perché qui il rischio è davvero una somma di effetti semplici. In quel caso non c'è dubbio. E anche se perdesse un millesimo o due, a una banca potrebbe convenire lo stesso: si spiega da sola e si difende meglio davanti a un giudice.

## Errori tipici

**Scambiare una spiegazione per una causa.** Il modello usa il reddito perché nei dati è legato al rimborso. Non vuol dire che un aumento di stipendio renda più puntuali. Per le cause servono esperimenti.

**Leggere feature gemelle una per una.** Se reddito e stipendio sono quasi uguali, il merito si divide tra le due e sembrano contare poco entrambe. Raggruppale, oppure tienine una.

**Creare persone impossibili.** Partial dependence e Shapley mescolano valori di persone diverse, e possono produrre un ventenne con trent'anni di lavoro. Il modello risponde comunque, ma quella risposta vale poco.

**Uno sfondo qualsiasi.** I valori di Shapley dicono "rispetto a chi". Se lo sfondo contiene solo clienti ricchi, a tutti gli altri risulterà un reddito basso. Usa un campione rappresentativo e scrivi quale.

**Controllare l'equità una volta sola.** I clienti cambiano, il modello viene riaddestrato. Metti le metriche per gruppo nello stesso posto in cui controlli l'accuratezza.

**Guardare un gruppo alla volta.** Un modello può andare bene per le donne e per i giovani e male per le donne giovani. Se i numeri lo permettono, guarda anche le combinazioni.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Spiegazione globale | Che cosa conta per il modello in generale |
| Spiegazione locale | Perché il modello ha dato quella risposta in quel caso |
| Partial dependence | La previsione media al variare di una sola colonna |
| ICE | Le stesse curve, una per persona |
| Valore di Shapley | La quota di previsione attribuita a una feature, in media su tutti gli ordini |
| Sfondo | Il campione con cui si sostituiscono le feature "non ancora arrivate" |
| Controfattuale | Il cambiamento più piccolo che ribalta la decisione |
| Proxy | Una colonna che ne contiene di nascosto un'altra |
| Demographic parity | La stessa quota di sì in ogni gruppo |
| Equal opportunity | La stessa quota di sì tra chi se lo merita, in ogni gruppo |
| Predictive parity | Un sì vale lo stesso in ogni gruppo |
| Model card | La scheda con scopo, dati, metriche e limiti di un modello |

## Esercizio: Un perché per ogni decisione

Tre strumenti che funzionano con qualsiasi modello, perché lo usano solo come una funzione: gli dai una tabella, ti dà le previsioni.

- **`sampled_shapley`** stima i valori di Shapley con pochi ordini casuali invece di provarli tutti. *Suggerimento: parti da una copia dello sfondo e, a ogni passo, scrivi il valore della persona in un'intera colonna. La previsione di un passo è il "prima" del successivo, così chiami il modello una volta sola.*
- **`group_report`** calcola i tre criteri di equità per ogni gruppo. *Suggerimento: cambia il denominatore, cioè su chi fai la media. Se sono meno di `smallest` persone, restituisci `None`.*
- **`smallest_change`** cerca il cambiamento meno costoso che ribalta la decisione. *Suggerimento: elenca tutte le opzioni, compresa quella vuota, ordinale per costo e fermati alla prima che funziona.*

Una proprietà da sfruttare per controllarti: anche con un solo ordine, i valori di Shapley sommano sempre alla differenza tra la previsione e la partenza.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 22
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Un modello dà 10 senza informazioni, 16 sapendo l'età, 12 sapendo la città, 22 sapendo entrambe. Calcola i valori di Shapley di età e città e controlla che la somma torni. *Suggerimento: ci sono solo due ordini.*
2. **Shapley a campione.** Invece di tutti i gruppi, estrai 50 ordini a caso e fai la media dei contributi. Quanto ti allontani dai valori del passo 4? E con 500 ordini? *Suggerimento: in un ordine ti servono 6 valori di `value`, uno in più delle feature.*
3. **Un proxy vero.** Prova a prevedere il gruppo a partire dalle altre colonne, con e senza la zona. Che AUC ottieni? Che cosa ti dice? *Suggerimento: 0,5 vorrebbe dire che le colonne non sanno niente del gruppo.*
4. **Scrivi la risposta.** Prendi tre clienti rifiutati e scrivi per ciascuno due frasi: che cosa ha pesato e che cosa potrebbe cambiare. Falle leggere a qualcuno che non sa niente di machine learning. *Suggerimento: niente numeri con tre decimali.*

**Hai finito quando** per qualsiasi cliente sai dire i due motivi principali, un cambiamento realistico che porterebbe a un sì, e quanto è diverso il trattamento dei due gruppi secondo il criterio che hai scelto.

## Mettiti alla prova

**1. Che cosa mostra un grafico di partial dependence?**

- **A.** Come cambia in media la previsione quando cambi una colonna e lasci ferme le altre
- **B.** Quali righe del dataset sono sbagliate
- **C.** La correlazione tra due colonne

<details>
<summary>Risposta</summary>

**A.** Prendi le stesse persone, cambi una colonna per tutte e fai la media delle previsioni. Racconta il modello, non il mondo.

</details>

**2. I valori di Shapley di un cliente sommano sempre a…**

- **A.** 1
- **B.** La differenza tra la sua previsione e quella media di partenza
- **C.** L'accuratezza del modello

<details>
<summary>Risposta</summary>

**B.** È la loro proprietà più utile: ogni pezzo della differenza viene attribuito a una feature, senza avanzi.

</details>

**3. Il valore di Shapley del reddito è −0,12. Che cosa puoi dire?**

- **A.** Che guadagnando di più Marco ripagherebbe di sicuro
- **B.** Che il reddito è la causa dei suoi ritardi
- **C.** Che nel modello il suo reddito abbassa la previsione di 12 punti rispetto al cliente tipico

<details>
<summary>Risposta</summary>

**C.** Una spiegazione del modello non è una spiegazione del mondo. Dice come ha ragionato il modello, non che cosa causa che cosa.

</details>

**4. Togli dal modello la colonna «gruppo». Il modello diventa equo?**

- **A.** Sì, non può usare ciò che non vede
- **B.** Non per forza: altre colonne possono contenere la stessa informazione
- **C.** Sì, ma solo con i modelli lineari

<details>
<summary>Risposta</summary>

**B.** Il CAP, il reddito o la scuola possono fare da proxy. Per accorgertene devi misurare i risultati gruppo per gruppo.

</details>

**5. Che cosa chiede l'equal opportunity?**

- **A.** Che tutti i gruppi abbiano la stessa quota di approvati
- **B.** Che il modello non sbagli mai
- **C.** Che, tra chi ripagherebbe davvero, ogni gruppo abbia la stessa probabilità di essere approvato

<details>
<summary>Risposta</summary>

**C.** La prima risposta è la demographic parity, un criterio diverso. Di solito i due non si possono rispettare insieme.

</details>

## Per approfondire

- [Interpretable Machine Learning (Molnar)](https://christophm.github.io/interpretable-ml-book/)
- [SHAP: documentazione](https://shap.readthedocs.io/en/latest/)
- [Fairlearn: user guide](https://fairlearn.org/main/user_guide/index.html)

---

[← 21. Anomaly detection: trovare quello che non dovrebbe esserci](../21-anomaly-detection/README.it.md) &nbsp;·&nbsp; [23. SQL per il machine learning →](../../04-data-from-the-database-to-streaming/23-sql-for-ml/README.it.md)
