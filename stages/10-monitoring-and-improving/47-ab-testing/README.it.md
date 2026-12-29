[ML Engineer from scratch](../../../README.it.md) / [Monitorare e migliorare](../README.it.md)

# A/B test: il modello nuovo serve davvero?

Un modello più accurato può far guadagnare meno. L'unico modo per saperlo è provarlo su metà degli utenti. Impari a farlo bene: quante persone servono, quanto aspettare e come non illudersi.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/10-monitoring-and-improving/47-ab-testing/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/ab-testing)

## A cosa serve

Hai un nuovo modello che ordina i prodotti di un negozio online. Sui dati del passato è nettamente migliore. Lo pubblichi di lunedì e le vendite salgono del 6%. Merito tuo?

Quella settimana c'erano anche i saldi. E faceva freddo. E il concorrente aveva il sito rotto. Confrontare "prima" e "dopo" non permette di separare il tuo modello da tutto il resto.

L'**A/B test** risolve il problema in modo elegante: nella **stessa** settimana metà degli utenti, scelta a caso, vede la versione vecchia (A), l'altra metà la nuova (B). Saldi, freddo e concorrenti colpiscono entrambi i gruppi allo stesso modo. L'unica differenza è il modello.

È lo stesso principio delle prove sui farmaci. E come lì, è facile sbagliare in modi che sembrano ragionevoli. In questa lezione vedrai:

- come assegnare gli utenti in modo stabile;
- quanti ne servono, prima di cominciare;
- perché due versioni identiche possono sembrare diverse;
- quanto costa sbirciare i risultati ogni giorno;
- come ottenere la stessa precisione con un terzo degli utenti.

## Come funziona

### Prima di tutto, quattro decisioni scritte

Prima di mostrare la versione nuova a chiunque, scrivi:

1. **l'ipotesi**: "i risultati più pertinenti fanno comprare di più";
2. **una metrica principale**, una sola, per esempio la percentuale di visitatori che acquista (**conversione**);
3. **le metriche di guardia**, che non devono peggiorare: velocità, resi, disiscrizioni;
4. **la durata**, calcolata, non improvvisata.

Dopo aver visto i numeri è troppo tardi: qualunque risultato troverebbe la sua giustificazione.

### Assegnare senza ricordare

Ogni utente deve vedere sempre la stessa versione. Invece di salvare un elenco, si usa l'hash, come nelle lezioni precedenti: un calcolo che trasforma il codice dell'utente in un numero tra 0 e 1. Sotto 0,5 va in B.

![Il numero dell'utente decide la versione](figures/split.it.svg)

*Nessun elenco da conservare: rifacendo il calcolo si ottiene la stessa risposta.*

Nell'hash entra anche il **nome dell'esperimento**. Altrimenti le stesse persone finirebbero sempre insieme nel gruppo B di ogni prova, e gli effetti si mescolerebbero.

### Una differenza e la sua incertezza

Se in A compra una quota $p_A$ di $n_A$ utenti e in B una quota $p_B$ di $n_B$, l'effetto è $p_B - p_A$. L'intervallo al 95% è

$$
(p_B - p_A) \;\pm\; 1{,}96 \sqrt{\frac{p_A(1-p_A)}{n_A} + \frac{p_B(1-p_B)}{n_B}}
$$

Sotto la radice ci sono i due errori standard che conosci dalla lezione di statistica, sommati. Con più utenti i denominatori crescono e l'intervallo si stringe.

![L'intervallo si stringe con più utenti](figures/intervals.it.svg)

*L'effetto vero è sempre lo stesso, un punto. Con 500 utenti l'intervallo contiene sia il disastro sia il trionfo.*

### Quanti utenti servono

La formula l'hai già vista in statistica: per notare una differenza $d$ partendo da una conversione $p$ servono, in ogni gruppo, circa

$$
n \approx \frac{16 \, p \, (1 - p)}{d^2}
$$

Il 16 deriva da due scelte abituali: accettare il 5% di falsi successi e avere l'80% di probabilità di accorgersi di un effetto che c'è davvero. Quest'ultima si chiama **potenza** del test.

![Quanti utenti servono per ogni effetto](figures/needed.it.svg)

*$d$ è al quadrato: cercare un effetto dimezzato costa quattro volte tanto.*

Dividi il numero per i visitatori giornalieri e ottieni la durata. Se viene più di un mese o due, l'effetto che cerchi è troppo piccolo per il tuo traffico: serve un cambiamento più coraggioso, o una metrica più sensibile.

### Quando manca qualcuno

Se hai chiesto metà e metà e trovi 20.000 da una parte e 17.244 dall'altra, qualcosa ha fatto sparire delle persone. Si chiama **sample ratio mismatch** (SRM). Non basta usare le percentuali, perché chi manca non è una persona qualunque.

![Chi resta dopo una pagina lenta](figures/lost.it.svg)

*La pagina di B è lenta. I clienti affezionati aspettano, gli occasionali se ne vanno prima di essere registrati. Chi resta compra di più, ma non perché B sia migliore.*

### Il prezzo di sbirciare

Il 5% di falsi successi vale se guardi **una volta**, alla fine. Se guardi ogni giorno e ti fermi appena il risultato è significativo, dai al caso venti occasioni invece di una.

![Quattordici test senza nessuna differenza](figures/peeking.it.svg)

*Ogni linea è un test tra due versioni identiche. Molte non superano mai il limite, ma quelle rosse almeno una volta sì.*

### Togliere il rumore che conosci già

I clienti sono molto diversi: c'è chi spende 5 euro e chi 200. Questa varietà nasconde un effetto da un euro. Ma quanto spende ognuno **lo sapevi già** dal mese prima. Il metodo **CUPED** toglie dalla metrica $y$ la parte prevedibile dalla spesa precedente $x$:

$$
y' = y - \theta \, (x - \bar{x})
\qquad
\theta = \frac{\text{cov}(x, y)}{\text{var}(x)}
$$

$\text{var}(x)$ è la varianza, che conosci già. $\text{cov}(x, y)$ è la **covarianza**: per ogni cliente si moltiplica la distanza di $x$ dalla sua media per quella di $y$ dalla sua, poi si fa la media dei prodotti. È positiva quando le due grandezze salgono insieme; divisa per le due deviazioni standard diventa la correlazione.

$\theta$ (theta) è la pendenza della retta che lega la spesa di ieri a quella di oggi, la stessa della regressione lineare. L'effetto di B resta intatto, perché $x$ è stato misurato **prima** del test e quindi B non può averlo cambiato.

![Lo stesso test con e senza CUPED](figures/cuped.it.svg)

*Sopra non si può dire niente. Sotto, con le stesse persone, lo zero è fuori dall'intervallo.*

## Scriviamo il codice

### Passo 1: assegnare gli utenti

Un hash del nome dell'esperimento e del codice utente, trasformato in un numero tra 0 e 1. `16` in `int(code, 16)` dice che il testo è scritto in base 16.

```python
import hashlib, math
import numpy as np
rng = np.random.default_rng(0)

def assign(user, experiment, share=0.5):                   # same user, always the same answer
    code = hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:8]
    return "B" if int(code, 16) / 2 ** 32 < share else "A"

print("user 7:", [assign(7, "new-ranking") for _ in range(4)])
one = [assign(u, "new-ranking") for u in range(20_000)]
two = [assign(u, "red-button") for u in range(20_000)]
print("in B:", one.count("B"), "of 20000")
both = sum(a == b == "B" for a, b in zip(one, two))
print(f"of those in B here, {both / one.count('B'):.0%} are in B in the other test too")
```
```text
user 7: ['A', 'A', 'A', 'A']
in B: 9977 of 20000
of those in B here, 50% are in B in the other test too
```

L'utente 7 è sempre in A. La divisione è quasi perfetta, 9.977 su 20.000. E chi è in B qui ha il 50% di probabilità di essere in B nell'altro test: i due esperimenti possono girare insieme senza disturbarsi.

### Passo 2: leggere un risultato

`analyse` calcola effetto, margine e p-value. La versione B è **davvero** migliore, 11% contro 10%, e lo sappiamo perché l'abbiamo deciso noi.

```python
def analyse(bought_a, n_a, bought_b, n_b):
    a, b = bought_a / n_a, bought_b / n_b
    se = math.sqrt(a * (1 - a) / n_a + b * (1 - b) / n_b)  # standard error of the difference
    p = math.erfc(abs(b - a) / se / math.sqrt(2))          # how often chance alone does this much
    return b - a, 1.96 * se, p

for n in (500, 5000, 50_000):                              # B is really better: 10% against 11%
    effect, margin, p = analyse(rng.binomial(n, 0.10), n, rng.binomial(n, 0.11), n)
    print(f"{n:6d} per group: {effect:+.1%} ± {margin:.1%}   p = {p:.3f}")
```
```text
   500 per group: +2.6% ± 4.0%   p = 0.197
  5000 per group: +0.0% ± 1.2%   p = 0.948
 50000 per group: +1.0% ± 0.4%   p = 0.000
```

Con 500 utenti l'effetto sembra di 2,6 punti: quasi il triplo del vero. Con 5.000 sembra nullo. Solo con 50.000 il numero è quello giusto e l'intervallo esclude lo zero.

Due lezioni in una tabella. **"Non significativo" non vuol dire "nessun effetto"**: vuol dire che non abbiamo guardato abbastanza. E i test piccoli, quando trovano qualcosa, tendono a **esagerarlo**.

### Passo 3: quanti utenti, e la verifica

Calcoliamo il numero con la formula, poi ripetiamo ogni test 3.000 volte per vedere quante volte l'effetto viene scoperto.

```python
def users_needed(p, d): return math.ceil(16 * p * (1 - p) / d ** 2)   # in each group

for d in (0.02, 0.01, 0.005):
    n = users_needed(0.10, d)
    found = np.mean([analyse(rng.binomial(n, 0.10), n, rng.binomial(n, 0.10 + d), n)[2] < 0.05
                     for _ in range(3000)])
    print(f"from 10% to {0.10 + d:.1%}: {n:6d} users per group, found {found:.0%} of the times")
```
```text
from 10% to 12.0%:   3601 users per group, found 78% of the times
from 10% to 11.0%:  14401 users per group, found 81% of the times
from 10% to 10.5%:  57601 users per group, found 80% of the times
```

Intorno all'80% in tutti e tre i casi, come promesso. Ma nota il resto: anche con un test ben progettato, **una volta su cinque** un miglioramento vero passa inosservato. E per mezzo punto servono 57.601 persone per gruppo.

### Passo 4: due versioni identiche che sembrano diverse

A e B sono lo stesso negozio. Il 30% dei clienti è affezionato e compra spesso. La pagina di B è lenta, e un occasionale su cinque se ne va prima che il sistema lo registri.

```python
def split_p(n_a, n_b):                                     # does the 50/50 split really look 50/50?
    return math.erfc(abs(n_a - n_b) / math.sqrt(n_a + n_b) / math.sqrt(2))

loyal = rng.random((2, 20_000)) < 0.3                      # A and B are identical: same shop
bought = rng.random((2, 20_000)) < np.where(loyal, 0.25, 0.03)
waited = loyal[1] | (rng.random(20_000) > 0.2)             # B is slow: some occasional ones leave
for name, b in (("everybody", bought[1]), ("those we recorded", bought[1][waited])):
    effect, margin, p = analyse(bought[0].sum(), 20_000, b.sum(), len(b))
    print(f"{name:17s} 20000/{len(b)}, effect {effect:+.1%} ± {margin:.1%}, "
          f"split check p = {split_p(20_000, len(b)):.4f}")
```
```text
everybody         20000/20000, effect -0.3% ± 0.6%, split check p = 1.0000
those we recorded 20000/17244, effect +0.7% ± 0.6%, split check p = 0.0000
```

Contando tutti, nessuna differenza: −0,3 ± 0,6. Contando solo chi è stato registrato, B sembra vincere: +0,7 ± 0,6, significativo. È falso: B è uguale, ed è anche più lenta.

L'unico segnale è nell'ultima colonna. Con una divisione a metà la probabilità di trovare 20.000 contro 17.244 per caso è praticamente zero. Regola: se quel numero è sotto 0,001, **non leggere il risultato**. Cerca il guasto.

### Passo 5: guardare ogni giorno

4.000 test tra versioni identiche. Contiamo quante volte ci si ferma gridando al successo, guardando una, due, cinque o venti volte.

```python
def false_alarms(looks, days=20, per_day=700, tests=4000): # A and B are IDENTICAL
    a = rng.binomial(per_day, 0.1, (tests, days)).cumsum(1)
    b = rng.binomial(per_day, 0.1, (tests, days)).cumsum(1)
    n = per_day * np.arange(1, days + 1)
    rate = (a + b) / (2 * n)
    z = np.abs(a - b) / n / np.sqrt(rate * (1 - rate) * 2 / n)
    when = np.linspace(days / looks, days, looks).round().astype(int) - 1
    return (z[:, when] > 1.96).any(1).mean()               # stops at the first "significant" day

for looks in (1, 2, 5, 20):
    print(f"looking {looks:2d} times: {false_alarms(looks):.0%} of false discoveries")
```
```text
looking  1 times: 5% of false discoveries
looking  2 times: 9% of false discoveries
looking  5 times: 13% of false discoveries
looking 20 times: 24% of false discoveries
```

Dal 5% al **24%**. Chi guarda ogni giorno dichiara un successo inesistente una volta su quattro.

Puoi guardare i risultati per controllare che non ci siano guasti. Non puoi **decidere** in base a loro. Se ti serve davvero fermarti prima, esistono metodi fatti apposta, i **test sequenziali**, che alzano il limite per compensare gli sguardi in più.

### Passo 6: CUPED

6.000 clienti per gruppo. B fa spendere davvero **un euro in più**. `np.cov(...)[0, 1]` è la covarianza tra le due spese.

```python
def cuped(now, before):                                    # removes what we already knew
    theta = np.cov(now, before)[0, 1] / before.var(ddof=1)
    return now - theta * (before - before.mean())

n = 6000
before = rng.gamma(2, 20, 2 * n)                           # euros spent the month before
now = 0.8 * before + rng.normal(10, 15, 2 * n)
now[n:] += 1.0                                             # B makes people spend one euro more
for name, y in (("as it is", now), ("with cuped", cuped(now, before))):
    effect, se = y[n:].mean() - y[:n].mean(), math.sqrt(y[:n].var() / n + y[n:].var() / n)
    print(f"{name:10s} {effect:+.2f} ± {1.96 * se:.2f} euros")
print(f"same precision with {1 - np.corrcoef(now, before)[0, 1] ** 2:.0%} of the users")
```
```text
as it is   +0.12 ± 0.97 euros
with cuped +0.66 ± 0.54 euros
same precision with 31% of the users
```

Senza correzione: +0,12 ± 0,97, quindi non sappiamo nemmeno il segno. Con CUPED: +0,66 ± 0,54. Lo zero è fuori, e l'euro vero è dentro l'intervallo.

L'ultima riga traduce il guadagno: la stessa precisione si otterrebbe con il **31%** degli utenti. Un test da dieci settimane ne richiederebbe poco più di tre. Funziona tanto meglio quanto più il passato somiglia al presente. Per i clienti nuovi, senza passato, non aiuta.

### Passo 7: troppe metriche

Ancora nessuna differenza tra A e B, ma guardiamo venti metriche insieme.

```python
def lucky(metrics, limit, tests=20_000):                   # again no difference between A and B
    z = np.abs(rng.normal(size=(tests, metrics)))
    return (z > limit).any(1).mean()

for metrics, limit in ((1, 1.96), (20, 1.96), (20, 3.02)): # 3.02 corresponds to p = 0.05 / 20
    print(f"{metrics:2d} metrics, limit {limit}: a false success in {lucky(metrics, limit):.0%}")
```
```text
 1 metrics, limit 1.96: a false success in 5%
20 metrics, limit 1.96: a false success in 64%
20 metrics, limit 3.02: a false success in 5%
```

Con venti metriche un falso successo compare **quasi due volte su tre**. Due rimedi. Il primo è decidere prima una sola metrica principale. Il secondo, se ne servono davvero venti, è essere più severi con ognuna: dividere 0,05 per 20. Si chiama **correzione di Bonferroni**, e riporta il rischio al 5%.

Per eseguirlo: `python learn.py run 47`.

## In produzione

### La vita di un test

| Fase | Che cosa si fa |
|---|---|
| Prima | Ipotesi, metrica principale, metriche di guardia, durata. Tutto scritto |
| Prova generale | Un **test A/A**: due gruppi, stessa versione. Deve risultare "nessuna differenza" |
| Avvio | 1% degli utenti per qualche ora, per scoprire i guasti |
| Durante | Si controllano errori, velocità e divisione dei gruppi. Non si decide |
| Fine | Si legge l'intervallo della metrica principale, poi le guardie |
| Dopo | Si scrive la decisione, anche quando il test non ha trovato niente |

Fai durare il test settimane **intere**: il sabato ci si comporta diversamente dal martedì.

### Decidere con un intervallo

Supponi che cambiare modello convenga solo se la conversione sale di almeno 0,3 punti, per coprire il costo in più.

| Intervallo | Decisione |
|---|---|
| Da +0,4 a +1,2 | Pubblica: anche nel caso peggiore conviene |
| Da +0,1 a +0,2 | È migliore, ma non abbastanza. Resta com'è |
| Da −0,5 a +1,5 | Non lo sai. Servono più dati |
| Da −0,9 a −0,2 | Peggiora. Tieni la vecchia e cerca di capire perché |

Con il solo p-value le prime due righe sembrerebbero uguali.

### L'entusiasmo dei primi giorni

Una novità attira clic perché è nuova. È il **novelty effect**, e svanisce. Esiste anche il contrario: chi è abituato alla vecchia versione all'inizio è più lento. Guarda l'effetto settimana per settimana: se cala, aspetta che si stabilizzi.

### Quando un A/B test non va bene

- **Gli utenti si influenzano.** In un'app di taxi, se il gruppo B prenota più auto, ne restano meno per A. Si divide allora per città o per fasce orarie.
- **Il traffico è poco.** Con 200 visitatori al giorno serviranno mesi. Meglio parlare con dieci clienti.
- **Il danno possibile è grave.** Non si prova a caso un modello medico su metà dei pazienti. Prima servono shadow, revisione di esperti e regole precise.
- **L'effetto arriva dopo un anno.** Scegli una metrica vicina che lo anticipi, e verifica ogni tanto che lo faccia davvero.

## Errori tipici

**L'utente cambia gruppo.** Apre il sito dal telefono e poi dal computer, con due codici diversi, e vede entrambe le versioni. Usa un codice legato all'account, quando c'è.

**Conti le visite invece delle persone.** Chi torna venti volte pesa venti volte, e le sue visite si somigliano. L'intervallo viene troppo stretto. L'unità di analisi deve essere la stessa dell'assegnazione: l'utente.

**Conti anche chi non ha visto niente.** Se la novità è in fondo alla pagina e solo il 10% ci arriva, gli altri annacquano l'effetto. Registra chi raggiunge quel punto, in **entrambi** i gruppi e con lo stesso codice.

**Scavi finché trovi qualcosa.** "Non funziona, però funziona per le donne sopra i 40 anni di mercoledì". Con abbastanza gruppi si trova sempre qualcosa. È un'idea per un **nuovo** test, non un risultato.

**Sommi test finiti male.** Un test fermo dopo due giorni perché andava male resta fuori dal rapporto, e quelli buoni ci entrano. Il quadro generale diventa falso. Registrali tutti.

**La metrica facile sostituisce quella giusta.** Più clic, ma anche più resi. Senza metriche di guardia avresti festeggiato.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| A/B test | Confrontare due versioni nello stesso momento, su gruppi scelti a caso |
| Conversione | La percentuale di visitatori che fa quello che speravi |
| Metrica di guardia | Una misura che non deve peggiorare |
| Potenza | La probabilità di accorgersi di un effetto che c'è |
| Sample ratio mismatch | Gruppi di dimensioni diverse da quelle previste: segno di un guasto |
| Peeking | Guardare i risultati di continuo e fermarsi quando conviene |
| Test sequenziale | Un metodo che permette di guardare più volte senza illudersi |
| CUPED | Togliere dalla metrica ciò che era già prevedibile prima del test |
| Test A/A | Due gruppi con la stessa versione, per provare il sistema |
| Novelty effect | L'interesse passeggero per qualcosa di nuovo |

## Esercizio: Leggere un A/B test senza farsi ingannare

Le tre funzioni che si usano, in quest'ordine, quando un test finisce.

- **`ratio_mismatch_p`** controlla che i due gruppi abbiano la dimensione prevista. Restituisce la probabilità di trovare per caso una divisione così squilibrata: sotto 0,001 il test è guasto e non si legge. *Suggerimento: su `n` utenti in B te ne aspetti `n * share_b`, con deviazione standard `sqrt(n * share_b * (1 - share_b))`. Poi `math.erfc(abs(z) / sqrt(2))`.*
- **`cuped`** toglie dalla metrica la parte già prevedibile da ciò che ogni utente faceva prima del test. *Suggerimento: è la formula della lezione. Se `before` è uguale per tutti la varianza è zero: restituisci la metrica così com'è.*
- **`effect`** calcola la differenza tra le medie e il suo intervallo. *Suggerimento: varianze con `ddof=1`, ognuna divisa per il numero di utenti del suo gruppo, poi la radice della somma.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 47
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Conversione del 5%, vuoi notare un punto in più. Quanti utenti per gruppo? Con 2.000 visitatori al giorno in tutto, quanti giorni? *Suggerimento: $16 \cdot 0{,}05 \cdot 0{,}95 / 0{,}01^2 = 7.600$; due gruppi, quindi 15.200 persone.*
2. **Un test A/A.** Usa `analyse` su due gruppi identici, 1.000 volte. Quante volte il p-value è sotto 0,05? *Suggerimento: deve venire circa il 5%. Se viene molto di più, il codice ha un errore.*
3. **Gruppi non uguali.** Assegna a B solo il 10% degli utenti e adatta `split_p`. *Suggerimento: il valore atteso di B è `n * share`, e la deviazione standard è la radice di `n * share * (1 - share)`.*
4. **Quanto conta il passato.** Nel passo 6 cambia 0,8 in 0,2, così la spesa precedente dice poco. Quanto aiuta ancora CUPED? *Suggerimento: guarda l'ultima riga, quella con il quadrato della correlazione.*

**Hai finito quando** scrivi un piano di una pagina per un test vero (ipotesi, metrica, guardie, durata calcolata, regola di decisione) e un'altra persona, leggendo solo quello, prende la tua stessa decisione davanti a tre intervalli inventati.

## Mettiti alla prova

**1. Il modello nuovo ha un'AUC più alta. Perché fare comunque un A/B test?**

- **A.** Perché l'AUC dice quanto prevede bene, non se gli utenti si comportano meglio
- **B.** Perché l'AUC è quasi sempre calcolata male
- **C.** Non serve, basta l'AUC

<details>
<summary>Risposta</summary>

**A.** Un modello può prevedere meglio cose che l'utente avrebbe fatto comunque, o essere più lento e farlo scappare.

</details>

**2. Hai deciso di far durare il test 14 giorni. Al quinto giorno la differenza è significativa. Che cosa fai?**

- **A.** Ti fermi e pubblichi B
- **B.** Allunghi il test a 30 giorni
- **C.** Vai avanti fino al giorno 14, come deciso

<details>
<summary>Risposta</summary>

**C.** Fermarsi al primo giorno buono fa salire i falsi successi dal 5% al 24%, come mostra la simulazione.

</details>

**3. Dovevi avere 20.000 utenti per gruppo. Ne hai 20.000 in A e 17.244 in B. Come leggi il risultato?**

- **A.** Confronti le percentuali: tengono già conto della differenza
- **B.** Non lo leggi: prima scopri dove sono finiti quelli che mancano
- **C.** Togli a caso 2.756 utenti da A

<details>
<summary>Risposta</summary>

**B.** Chi manca non è scomparso a caso. Nella lezione due versioni identiche sembrano diverse proprio per questo.

</details>

**4. Vuoi accorgerti di un miglioramento grande la metà. Quanti utenti in più ti servono?**

- **A.** Il doppio
- **B.** Quattro volte tanti
- **C.** La metà

<details>
<summary>Risposta</summary>

**B.** Nella formula la differenza è al quadrato: dividerla per due moltiplica gli utenti per quattro.

</details>

**5. Guardi 20 metriche e una migliora in modo significativo. Che cosa concludi?**

- **A.** Che B funziona su quella metrica
- **B.** Che servono altre 20 metriche
- **C.** Poco: con 20 metriche un falso successo capita quasi due volte su tre

<details>
<summary>Risposta</summary>

**C.** Per questo si sceglie prima una sola metrica principale. Le altre servono a capire, non a decidere.

</details>

## Per approfondire

- [Evan Miller: How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html)
- [Microsoft: Improving the Sensitivity of Online Controlled Experiments (CUPED)](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)
- [Spotify: Choosing a Sequential Testing Framework](https://spotify.engineering/2023/03/choosing-sequential-testing-framework-comparisons-and-discussions/)

---

[← 46. Piattaforme ML sul cloud: SageMaker, Azure ML e model registry](../../09-the-cloud/46-ml-platforms-cloud/README.it.md) &nbsp;·&nbsp; [48. Causal inference: misurare un effetto senza A/B test →](../48-causal-inference/README.it.md)
