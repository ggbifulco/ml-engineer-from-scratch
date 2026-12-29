[ML Engineer from scratch](../../../README.it.md) / [Reinforcement learning](../README.it.md)

# Reinforcement learning: imparare provando

Nessuno ti dice qual è la mossa giusta: provi, e scopri com'è andata. Scegli tra cinque trattorie, insegni a un robot ad arrivare alla ricarica senza cadere dalle scale e trovi quanti mazzi di rose comprare ogni sera.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/35-rl-basics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/rl-basics)

## A cosa serve

Ti sei trasferito in una città nuova. Vicino all'ufficio ci sono cinque trattorie, e ogni giorno devi scegliere dove pranzare. Non hai recensioni. Come fai?

Potresti provarle tutte una volta e poi tornare sempre in quella che ti è piaciuta di più. Oppure continuare a cambiare, per essere sicuro. Se torni sempre nello stesso posto rischi di non scoprire mai il migliore; se cambi sempre, mangi spesso male pur sapendo già dove si mangia bene.

Fin qui i modelli imparavano dagli **esempi con la risposta giusta**: questo è un gatto, dopo questa parola viene quest'altra. Qui la risposta giusta non te la dà nessuno. Fai una scelta, ricevi un **voto**, e ti arrangi. È il **reinforcement learning**, l'apprendimento per rinforzo: lo stesso modo in cui un bambino impara ad andare in bicicletta.

Oggi lo trovi in posti molto diversi: nei programmi che hanno battuto i campioni di Go, nei robot, nella scelta di quali notizie mostrare. E lo trovi nei modelli linguistici, che dopo aver letto miliardi di testi vengono raffinati proprio con i premi.

In questa lezione risolvi tre problemi, dal più semplice al più realistico:

- **le trattorie**: una scelta ripetuta, senza conseguenze sul giorno dopo;
- **un robot in magazzino**: una serie di mosse, in cui il premio arriva solo alla fine;
- **un negozio di fiori**: quante rose comprare stasera, sapendo che domani qualcuna sarà appassita.

Ti bastano Python, NumPy e l'idea di probabilità. Niente reti neurali: qui tutto quello che l'agente impara sta in una tabella che puoi leggere.

## Come funziona

### Esplorare o sfruttare

Torniamo alle trattorie. Ognuna ha una probabilità di farti mangiare bene, che tu non conosci: diciamo 45%, 55%, 70%, 50% e 60%. Ogni pranzo è un piccolo esperimento, con due usi possibili:

- **sfruttare** quello che sai già, andando nel posto che finora è andato meglio;
- **esplorare**, andando altrove per saperne di più.

In inglese si dice *exploit* ed *explore*, e il problema si chiama **multi-armed bandit**, dal soprannome delle slot machine, "banditi con un braccio solo": tante leve, ognuna con la sua probabilità nascosta.

Per misurare una strategia si usa il **regret**, il rimpianto: quanto hai perso rispetto a chi conosceva il posto migliore dal primo giorno.

$$
\text{regret} = T \cdot \mu^* - \sum_{t=1}^{T} r_t
$$

- $T$ è il numero di giorni;
- $\mu^*$ è la probabilità del posto migliore, qui 0,70;
- $r_t$ è il premio del giorno $t$: 1 se hai mangiato bene, 0 altrimenti.

In 1.000 giorni il massimo atteso è 700 pranzi buoni. Se ne hai fatti 629, il tuo regret è 71.

### Quattro strategie

**Greedy**, cioè "avido": provi tutto una volta, poi vai sempre dove la media è più alta.

**Epsilon-greedy**: come sopra, ma un giorno su dieci scegli a caso. Quella piccola parte di casualità si chiama $\varepsilon$ (epsilon), qui 0,1.

**UCB** (*upper confidence bound*): a ogni posto dai la sua media **più un bonus**, che è grande se ci sei stato poche volte.

$$
\text{punteggio}_a = \bar{r}_a + \sqrt{\frac{\ln t}{2\, n_a}}
$$

Qui $\bar{r}_a$ è la media dei premi del posto $a$, $n_a$ il numero di visite e $t$ il giorno. Al centesimo giorno, un posto visitato 4 volte ha un bonus di $\sqrt{4{,}6 / 8} = 0{,}76$, uno visitato 50 volte solo di $\sqrt{4{,}6 / 100} = 0{,}21$. È ottimismo ragionato: "finché non ti conosco bene, ti do fiducia".

**Thompson sampling**: per ogni posto immagini un valore plausibile, visti i pranzi fatti, e vai dove quello immaginato è più alto. Con 2 pranzi buoni su 3 i valori plausibili vanno dal 25 al 90%, quindi a volte ci torni. Con 20 buoni su 50 stanno tra il 30 e il 50%, e non ci torni quasi più.

### Quando le scelte hanno conseguenze

Alle trattorie non importa dove hai mangiato ieri. Ma quasi tutti i problemi interessanti sono diversi: la mossa di adesso cambia la situazione in cui ti troverai dopo.

![Il ciclo: agisci, guardi che cosa succede, agisci di nuovo](figures/loop.it.svg)

*L'agente vede solo lo stato e il premio. Le regole dell'ambiente non le conosce.*

Servono sei parole, e poi il vocabolario è completo.

- L'**agente** è chi decide. L'**ambiente** è tutto il resto.
- Lo **stato** è la situazione attuale: per il robot, la cella in cui si trova.
- L'**azione** è quello che può fare: su, giù, sinistra, destra.
- Il **premio** (*reward*) è un numero che arriva dopo ogni azione. Può essere negativo.
- La **policy** è la regola che dice quale azione fare in ogni stato. È ciò che vogliamo imparare.

Un **episodio** è una partita intera, dalla partenza alla fine.

### Il magazzino

Ecco l'ambiente del robot. Deve raggiungere la base di ricarica. Ogni mossa costa 1 punto di batteria, la ricarica ne vale 10, cadere dalle scale costa 30.

![Il magazzino: la strada corta passa accanto alle scale](figures/map.it.svg)

*Le due strade possibili, dal robot alla base di ricarica.*

Il pavimento è bagnato: una volta su dieci le ruote slittano, e il robot si muove in una direzione a caso. Quindi la strada più corta, che corre lungo le scale, è anche la più pericolosa.

Qui nasce la difficoltà vera del reinforcement learning. Il premio grande arriva **alla fine**. Se il robot cade alla sesta mossa, quale delle sei era quella sbagliata?

### Quanto vale un premio futuro

Primo passo: decidere quanto contano i premi lontani. Si moltiplica ogni premio per un fattore $\gamma$ (gamma) per ogni mossa di attesa:

$$
G = r_1 + \gamma\, r_2 + \gamma^2\, r_3 + \gamma^3\, r_4 + \dots
$$

- $r_1$ è il premio della prossima mossa, $r_2$ quello della successiva;
- $\gamma$ è lo **sconto**, un numero tra 0 e 1;
- $G$ è il **ritorno**: tutto quello che ti aspetta, visto da adesso.

![Quanto vale oggi un premio futuro di 1](figures/discount.it.svg)

*Con gamma 0,95 un premio lontano venti mosse conta circa un terzo.*

Con la strada corta e il pavimento asciutto, il robot fa 6 mosse da −1 e la settima lo porta alla ricarica. Con $\gamma = 0{,}95$ i sei costi valgono in tutto −5,3, e i 10 punti finali valgono $0{,}95^6 \times 10 = 7{,}35$. Il ritorno è circa **2,1**. Ritroverai questo numero nel codice.

Con $\gamma$ basso l'agente è impaziente e vede solo il premio immediato. Con $\gamma$ vicino a 1 guarda lontano, ma impara più lentamente.

### L'idea che risolve tutto: Bellman

Chiamiamo **valore** di una cella, $V(s)$, il ritorno che ci si può aspettare partendo da lì e giocando bene. Se conoscessi il valore di ogni cella, scegliere sarebbe facile: vai verso quella che vale di più.

Come si calcola? Guardando **un passo solo**:

$$
V(s) = \max_a \; \mathbb{E}\big[\, r + \gamma\, V(s') \,\big]
$$

- $s$ è la cella in cui sei, $s'$ quella in cui arrivi;
- $r$ è il premio della mossa;
- $\mathbb{E}$ è la media sui casi possibili, perché puoi slittare;
- $\max_a$ vuol dire "con la mossa migliore".

In parole: **una posizione vale il premio della prossima mossa, più quanto vale il posto dove finisci**. È come chiedere la strada: non ti serve conoscere tutto il percorso, ti basta sapere quanto manca dal prossimo incrocio.

![Il valore di ogni cella con il pavimento bagnato, e la mossa migliore](figures/values.it.svg)

*Più la cella è chiara, più vale. I numeri vengono dal codice del passo 3.*

Controlliamo la cella sopra la ricarica. Con la mossa "giù" si arriva in fondo il 92,5% delle volte (90% più un quarto del 10% di slittamenti). Le altre tre direzioni hanno il 2,5% ciascuna:

$$
0{,}925 \times 10 + 0{,}025 \times (6{,}7 + 5{,}7 + 8{,}3) = 9{,}8
$$

I tre numeri tra parentesi sono $-1 + 0{,}95$ per il valore della cella in cui si finisce: 8,1 sopra, 7,1 a sinistra, 9,8 se si sbatte contro il muro e si resta lì.

### Imparare senza la mappa: Q-learning

Per usare quella formula devi sapere **in anticipo** quanto si slitta e dove portano le mosse. Di solito non lo sai.

Il **Q-learning** ne fa a meno. Tiene una tabella $Q(s, a)$: quanto vale fare l'azione $a$ nello stato $s$. All'inizio è piena di zeri. Dopo ogni mossa corregge una sola casella:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \big[\, r + \gamma \max_{a'} Q(s', a') - Q(s, a) \,\big]
$$

- $r + \gamma \max_{a'} Q(s', a')$ è quello che l'esperienza appena fatta suggerisce: premio più valore del posto dove sei finito;
- la parentesi è la **sorpresa**, cioè la differenza tra quello che è successo e quello che ti aspettavi;
- $\alpha$ è il learning rate, qui 0,1: correggi solo un decimo della sorpresa.

Seguiamolo. La prima volta che il robot arriva alla ricarica, la casella "sopra la ricarica, giù" passa da 0 a $0 + 0{,}1 \times (10 - 0) = 1$. La seconda volta va a $1 + 0{,}1 \times (10 - 1) = 1{,}9$. Ora quella cella vale qualcosa, e la volta successiva anche chi arriva **nella cella prima** riceve un aggiornamento: $-1 + 0{,}95 \times 1{,}9 = 0{,}8$.

Il premio finale torna indietro una cella alla volta, partita dopo partita. È così che si risponde alla domanda "quale mossa era quella giusta?".

## Scriviamo il codice

### Passo 1: cinque trattorie, quattro strategie

Simuliamo 500 vite in parallelo, ognuna di 1.000 giorni. `good` conta i pranzi buoni e `visits` le visite, con una riga per vita e una colonna per trattoria. Ogni strategia riceve solo questi due numeri: le probabilità vere, `liked`, non le vede.

In `thompson`, `rng.beta` estrae un valore plausibile per una probabilità, dati i successi e gli insuccessi visti finora.

```python
import numpy as np
rng = np.random.default_rng(0)

liked = np.array([0.45, 0.55, 0.70, 0.50, 0.60])           # five trattorias: chance of a good lunch
def lunches(choose, days=1000, lives=500):
    """Many lives in parallel. Returns how often, day by day, each life ate at the best place"""
    good, visits = np.zeros((lives, 5)), np.zeros((lives, 5))
    best, everyone = np.zeros(days), np.arange(lives)
    for day in range(days):
        a = choose(good, visits, day)
        good[everyone, a] += rng.random(lives) < liked[a]  # the reward: 1 if the lunch was good
        visits[everyone, a] += 1
        best[day] = (a == 2).mean()
    return best, (good.sum(1) / days).mean()

def mean(good, visits): return good / np.maximum(visits, 1)
def greedy(good, visits, day):                             # try each once, then always the best
    return np.full(len(good), day) if day < 5 else mean(good, visits).argmax(1)
def epsilon_greedy(good, visits, day, epsilon=0.1):        # one day in ten, at random
    at_random = rng.random(len(good)) < epsilon
    return np.where(at_random, rng.integers(5, size=len(good)), greedy(good, visits, day))
def ucb(good, visits, day):                                # a bonus for places rarely visited
    if day < 5: return np.full(len(good), day)
    return (mean(good, visits) + np.sqrt(0.5 * np.log(day) / visits)).argmax(1)
def thompson(good, visits, day):                           # imagine plausible values, take the best
    return rng.beta(good + 1, visits - good + 1).argmax(1)

for choose in (greedy, epsilon_greedy, ucb, thompson):
    best, reward = lunches(choose)
    print(f"{choose.__name__:15s} good lunches {reward:.1%}   best place, last day {best[-1]:.0%}")
```
```text
greedy          good lunches 62.9%   best place, last day 54%
epsilon_greedy  good lunches 66.3%   best place, last day 84%
ucb             good lunches 65.9%   best place, last day 88%
thompson        good lunches 67.0%   best place, last day 93%
```

![Quante persone, giorno per giorno, scelgono la trattoria migliore](figures/bandits.it.svg)

*Media di 1.500 vite simulate.*

Greedy si ferma presto: quasi metà delle persone resta **per sempre** in un posto mediocre, perché il migliore è capitato in una giornata storta. Epsilon-greedy trova quasi sempre quello giusto, ma continua a sprecare un pranzo su dieci anche dopo mille giorni.

Thompson vince: 67 pranzi buoni su 100, contro un massimo di 70. Esplora molto all'inizio e smette da solo quando non serve più.

### Passo 2: il magazzino

La mappa è una lista di righe. `arrive` dice dove porta una mossa, quanto rende e se la partita finisce. `step` aggiunge lo slittamento. Per avere un punto di riferimento facciamo muovere il robot a caso.

```python
MAP = ["..#...",                                           # # shelf, D charging dock
       "......",
       "......",
       ".SSSSD"]                                           # S stairs: the robot falls and breaks
ROWS, COLS, START = 4, 6, (3, 0)
MOVES = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}
ARROWS = list(MOVES)

def arrive(cell, arrow):
    """Where a move leads, what it earns, whether it ends there"""
    r, c = cell[0] + MOVES[arrow][0], cell[1] + MOVES[arrow][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or MAP[r][c] == "#": r, c = cell           # a bump
    if MAP[r][c] == "D": return (r, c), 10, True
    if MAP[r][c] == "S": return (r, c), -30, True
    return (r, c), -1, False                               # every move uses up some battery

def step(cell, arrow, slip=0.1):                           # on a wet floor it may go anywhere
    return arrive(cell, ARROWS[rng.integers(4)] if rng.random() < slip else arrow)

def play(policy, slip=0.1, limit=100):
    cell, total = START, 0
    for _ in range(limit):
        cell, reward, end = step(cell, policy(cell), slip)
        total += reward
        if end: break
    return total, MAP[cell[0]][cell[1]]

def report(name, policy, games=5000):
    out = [play(policy) for _ in range(games)]
    where = [place for _, place in out]
    print(f"{name:22s} average reward {np.mean([t for t, _ in out]):6.1f}"
          f"   dock {where.count('D') / games:4.0%}   stairs {where.count('S') / games:4.0%}")

report("moves at random", lambda cell: ARROWS[rng.integers(4)])
```
```text
moves at random        average reward  -38.5   dock   2%   stairs  98%
```

A caso cade dalle scale 98 volte su 100. C'è da lavorare.

### Passo 3: la soluzione perfetta, se conosci le regole

`look_ahead` è la parte destra dell'equazione di Bellman: fa la media sui possibili slittamenti. `value_iteration` parte da valori tutti a zero e applica la formula a ogni cella, 200 volte. A ogni giro l'informazione sulla ricarica si allarga di una cella.

```python
CELLS = [(r, c) for r in range(ROWS) for c in range(COLS) if MAP[r][c] == "."]

def look_ahead(V, cell, arrow, slip, gamma):               # Bellman: reward now + value of later
    total = 0
    for a in ARROWS:
        chance = (1 - slip) * (a == arrow) + slip / 4
        new, reward, end = arrive(cell, a)
        total += chance * (reward + (0 if end else gamma * V[new]))
    return total

def value_iteration(slip, gamma=0.95, turns=200):
    V = dict.fromkeys(CELLS, 0.0)
    for _ in range(turns):
        V = {cell: max(look_ahead(V, cell, a, slip, gamma) for a in ARROWS) for cell in CELLS}
    return V, {cell: max(ARROWS, key=lambda a: look_ahead(V, cell, a, slip, gamma))
               for cell in CELLS}

def show(policy):
    for r in range(ROWS): print("  ", *[policy.get((r, c), MAP[r][c]) for c in range(COLS)])

for slip in (0.0, 0.1):
    V, best = value_iteration(slip)
    print(f"slippery {slip:.0%}: value of the start {V[START]:.1f}")
    show(best)
report("best possible", best.get)
```
```text
slippery 0%: value of the start 2.1
   v v # v v v
   v v v v v v
   > > > > > v
   ^ S S S S D
slippery 10%: value of the start -2.0
   > v # > > v
   > > > > > v
   ^ > > > > v
   ^ S S S S D
best possible          average reward   -0.1   dock  97%   stairs   3%
```

Leggi le frecce partendo dal robot, in basso a sinistra.

- **Pavimento asciutto**: sale di una riga e va dritto, a filo delle scale. Il valore della partenza è 2,1, proprio il numero calcolato a mano.
- **Pavimento bagnato**: sale di **due** righe e fa il giro largo. Due mosse in più, in cambio di un rischio molto minore. Nessuno ha scritto "stai lontano dalle scale": viene fuori dai conti.

Anche giocando alla perfezione, 3 volte su 100 si cade: una scala è attaccata alla partenza, e lo slittamento della prima mossa non lo può evitare nessuno.

### Passo 4: Q-learning

Ora togliamo la mappa. `q_learning` riceve soltanto `step`: prova una mossa, vede dove finisce e corregge una casella della tabella. Una mossa su dieci è a caso, come con le trattorie.

```python
def q_learning(episodes, epsilon=0.1, alpha=0.1, gamma=0.95, env=step):
    """Learns the value of every move in every cell, just by trying"""
    Q = {cell: dict.fromkeys(ARROWS, 0.0) for cell in CELLS}
    history = []
    for _ in range(episodes):
        cell, total = START, 0
        for _ in range(100):
            greedy = max(Q[cell], key=Q[cell].get)
            arrow = ARROWS[rng.integers(4)] if rng.random() < epsilon else greedy
            new, reward, end = env(cell, arrow)
            target = reward + (0 if end else gamma * max(Q[new].values()))
            Q[cell][arrow] += alpha * (target - Q[cell][arrow])          # one step towards it
            cell, total = new, total + reward
            if end: break
        history.append(total)
    return Q, history

for episodes in (50, 200, 1000, 5000):
    Q, history = q_learning(episodes)
    report(f"after {episodes} attempts", lambda cell: max(Q[cell], key=Q[cell].get))
show({cell: max(Q[cell], key=Q[cell].get) for cell in CELLS})
```
```text
after 50 attempts      average reward  -67.0   dock  11%   stairs  65%
after 200 attempts     average reward   -0.2   dock  97%   stairs   3%
after 1000 attempts    average reward   -0.3   dock  96%   stairs   4%
after 5000 attempts    average reward   -0.1   dock  97%   stairs   3%
   v v # v v v
   > > > > > v
   ^ ^ > > > v
   ^ S S S S D
```

![Imparare provando: la media di 30 robot](figures/learning.it.svg)

*Ogni punto è la media di 15 partite consecutive.*

Dopo 50 tentativi è ancora un disastro, dopo 200 gioca quasi come la soluzione perfetta, **senza che nessuno gli abbia spiegato le regole**. Ha trovato da solo il giro largo.

Nota la linea blu del grafico: resta un po' sotto il massimo. Durante il training una mossa su dieci è a caso, e ogni tanto cade per colpa dell'esplorazione. I risultati stampati sopra, invece, sono senza mosse a caso.

### Passo 5: attento a quello che chiedi

Il robot impara lento all'inizio, perché il premio è lontano. Viene naturale incoraggiarlo: 5 punti ogni volta che si avvicina.

```python
def to_dock(cell): return abs(cell[0] - 3) + abs(cell[1] - 5)            # moves still needed

def encouraging(cell, arrow):                              # "5 points whenever it gets closer!"
    new, reward, end = step(cell, arrow)
    return new, reward + 5 * (to_dock(new) < to_dock(cell)), end

Q, history = q_learning(5000, env=encouraging)
print(f"score by its own count: {np.mean(history[-500:]):.0f} points a game")
report("what really happens", lambda cell: max(Q[cell], key=Q[cell].get))
cell, tour = START, []
for _ in range(14):
    tour.append(max(Q[cell], key=Q[cell].get))
    cell, _, _ = step(cell, tour[-1], slip=0)
print("its moves:", *tour)
```
```text
score by its own count: 110 points a game
what really happens    average reward  -56.6   dock  63%   stairs   5%
its moves: ^ ^ > > > > > v ^ v ^ v ^ v
```

Secondo i suoi conti va benissimo: 110 punti a partita. In realtà è peggio che muoversi a caso.

Guarda le mosse: arriva accanto alla ricarica, e poi `^ v ^ v ^ v`. Si allontana e si riavvicina, incassando 5 punti ogni volta. Entrare nella ricarica farebbe finire la partita, e il guadagno.

Si chiama **reward hacking**, e non è un errore dell'algoritmo: ha massimizzato esattamente quello che gli abbiamo chiesto. Un rimedio, qui, è togliere 5 punti quando si allontana: così andare avanti e indietro non rende più niente.

### Passo 6: il negozio di fiori

Passiamo a un problema vero. Ogni sera decidi quanti mazzi di rose ordinare. Si vendono a 10 euro e ne costano 4, ma ogni consegna costa 8 euro. Ogni giorno passano in media 4 clienti, e un mazzo invenduto su cinque appassisce.

- **Stato**: i mazzi rimasti in frigo, da 0 a 15.
- **Azione**: quanti ordinarne.
- **Premio**: il guadagno del giorno.

L'algoritmo è identico a prima, cambia solo la tabella. L'esplorazione parte altissima e scende un po' alla volta.

```python
SPACE = 15                                                 # bunches of roses that fit in the fridge
def day(stock, order):
    """Order in the evening, sell the next day. Returns the new stock and the profit"""
    stock = min(stock + order, SPACE)
    sold = min(stock, rng.poisson(4))
    left = stock - sold
    wilted = rng.binomial(left, 0.2)                       # one in five does not last
    return left - wilted, 10 * sold - 4 * order - 8 * (order > 0)        # 8 euros per delivery

def profit(rule, days=20_000):
    stock, total = 0, 0
    for _ in range(days):
        stock, gain = day(stock, rule(stock))
        total += gain
    return total / days

Q, stock = np.zeros((SPACE + 1, SPACE + 1)), 0             # Q[bunches left, bunches ordered]
for t in range(400_000):
    alpha, epsilon = 0.1 * 0.99999 ** t, max(0.05, 1 - t / 100_000)
    order = rng.integers(SPACE + 1 - stock) if rng.random() < epsilon \
        else Q[stock, :SPACE + 1 - stock].argmax()
    new, gain = day(stock, order)
    Q[stock, order] += alpha * (gain + 0.95 * Q[new, :SPACE + 1 - new].max() - Q[stock, order])
    stock = new
learned = [int(Q[s, :SPACE + 1 - s].argmax()) for s in range(SPACE + 1)]
print("bunches left   ", *[f"{s:2d}" for s in range(SPACE + 1)])
print("bunches to buy ", *[f"{o:2d}" for o in learned])
print(f"always 4 a day {profit(lambda s: min(4, SPACE - s)):.2f} euros,",
      f"back to 6 every evening {profit(lambda s: max(6 - s, 0)):.2f},",
      f"learned {profit(lambda s: learned[s]):.2f}")
```
```text
bunches left     0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
bunches to buy  11  9  8  0  0  0  0  0  0  0  0  0  0  1  1  0
always 4 a day 11.95 euros, back to 6 every evening 13.22, learned 15.47
```

![La regola scoperta: aspettare, poi fare il pieno](figures/florist.it.svg)

*A sinistra la regola imparata, a destra quanto rende rispetto a due regole semplici.*

La regola è leggibile: **finché hai almeno 3 mazzi non ordinare, poi fai il pieno**, fino a circa 11. Così la consegna si paga una volta ogni due o tre giorni. Rende 15,47 euro al giorno, contro i 13,22 di chi riporta il frigo a 6 mazzi ogni sera: il 17% in più.

Gli 1 in fondo alla riga, con 13 e 14 mazzi rimasti, non hanno senso. In quelle situazioni il negozio non ci finisce quasi mai, quindi la tabella ha pochissima esperienza. Un agente è affidabile solo **dove è già stato**.

Per eseguirlo: `python learn.py run 35`.

## In produzione

### Il più usato è il più semplice

Nelle aziende il reinforcement learning che si incontra più spesso è il **bandit**: quale titolo mostrare, quale oggetto dare a una email, quale offerta proporre. La scelta di oggi non cambia quella di domani, e il voto arriva in fretta.

Per Thompson sampling servono due contatori per ogni opzione. Tutto il "modello" è qui:

```python
import random

opened = {"Your order is on its way": 0, "Good news about your parcel": 0, "Tracking details inside": 0}
ignored = dict.fromkeys(opened, 0)

def choose():
    return max(opened, key=lambda s: random.betavariate(opened[s] + 1, ignored[s] + 1))

def record(subject, was_opened):           # to be called when the answer is known, not before
    (opened if was_opened else ignored)[subject] += 1

subject = choose()
record(subject, was_opened=True)
print(subject, opened)
```

Se la scelta migliore dipende da **chi** hai davanti, si passa ai **contextual bandit**: invece di una media per opzione, un piccolo modello che prevede il premio dalle caratteristiche della persona.

Un'alternativa più nota è l'**A/B test**: si dividono le persone a metà, si aspetta, poi si sceglie. Il bandit spreca meno, perché sposta subito le persone verso l'opzione migliore. L'A/B test dà una misura più pulita di **quanto** è migliore. Se la decisione è importante e definitiva, meglio l'A/B test.

### Quale strumento per quale problema

| Situazione | Che cosa usare |
|---|---|
| Le conseguenze si vedono subito, poche opzioni | Bandit |
| Come sopra, ma dipende dalla persona | Contextual bandit |
| Mosse in sequenza, regole note, pochi stati | Value iteration, o un algoritmo di ottimizzazione |
| Mosse in sequenza, regole ignote, pochi stati | Q-learning con la tabella |
| Stati infiniti: immagini, sensori, testi | Reinforcement learning con reti neurali |
| Hai già migliaia di esempi di mosse giuste | Imparare da quelli, senza reinforcement learning |

L'ultima riga vale più di tutte le altre. Il reinforcement learning ha bisogno di moltissimi tentativi: se conosci già la risposta giusta, insegnala direttamente.

### Prima un simulatore

Il fioraio non può sbagliare per 400.000 sere. Il training si fa in un **simulatore**, un programma che imita il mondo, come la nostra funzione `day`. L'agente però diventa bravo **nel simulatore**, difetti compresi: se i clienti veri sono 6 e non 4, la sua regola è sbagliata.

Un percorso prudente ha quattro tappe:

1. costruisci il simulatore dai dati storici, e controlla che riproduca il passato;
2. allena l'agente variando i parametri del simulatore: 3, 4, 5, 6 clienti;
3. fallo lavorare "in ombra": propone, ma decide ancora una persona, e confronti;
4. lascialo decidere entro limiti fissi, per esempio mai più di 12 mazzi.

E confrontalo sempre con una **regola semplice**. Se "torna a 6 ogni sera" rende quasi uguale, tieni quella: la capiscono tutti.

### Registra con che probabilità hai scelto

Se un giorno vorrai valutare una regola nuova usando i dati vecchi, ti servirà sapere, per ogni scelta passata, **quanto era probabile** che venisse fatta. Salva stato, azione, premio e probabilità. Aggiungerla dopo è impossibile.

### E i modelli linguistici?

Le parole sono le stesse. Lo stato è il testo scritto fin qui, l'azione è il prossimo token, l'episodio è la risposta intera, il premio arriva alla fine: la soluzione era giusta? Una persona l'ha preferita? E il reward hacking è identico: se premi le risposte che **sembrano** convincenti, il modello impara a sembrare convincente.

## Errori tipici

**Il premio non dice quello che vuoi.** "Avvicinati" non è "arriva". Prima di lanciare il training chiediti: qual è il modo più pigro o più furbo di ottenere questo punteggio? Poi guarda giocare l'agente, non solo la curva.

**Smetti di esplorare troppo presto.** La curva si appiattisce e sembra che abbia finito di imparare. Forse è solo bloccato, come chi torna sempre nella stessa trattoria.

**Valuti l'agente mentre esplora.** Una parte delle mosse è a caso, quindi il punteggio è più basso di quello vero. Fai partite separate con $\varepsilon = 0$.

**Lo stato non contiene quello che serve.** Se il sabato si vende il triplo e lo stato è solo il numero di mazzi, l'agente non può impararlo. Chiediti che cosa vorrebbe sapere una persona al suo posto.

**Un solo tentativo, un solo seed.** Nel reinforcement learning la fortuna pesa molto: con un'altra estrazione gli stessi 50 tentativi davano un robot già bravo. Ripeti con almeno 5 seed.

**Usi il reinforcement learning dove basta una formula.** Per molti problemi di scorte, turni e percorsi esistono algoritmi esatti, più veloci e con garanzie.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Agente e ambiente | Chi decide, e tutto quello che gli sta intorno |
| Stato | La situazione attuale, con le informazioni per decidere |
| Premio (*reward*) | Il numero che arriva dopo ogni azione |
| Policy | La regola che associa a ogni stato un'azione |
| Episodio | Una partita intera |
| Esplorare e sfruttare | Provare cose nuove, o usare quello che già funziona |
| Multi-armed bandit | Una scelta ripetuta che non cambia la situazione futura |
| Regret | Quanto si è perso rispetto alla scelta migliore |
| Sconto (gamma) | Quanto conta un premio lontano |
| Ritorno | La somma scontata dei premi futuri |
| Valore di uno stato | Il ritorno atteso partendo da lì e giocando bene |
| Equazione di Bellman | Valore = premio di adesso + valore scontato di dopo |
| Q-learning | Imparare il valore di ogni azione dall'esperienza |
| Reward hacking | Ottenere il punteggio senza fare quello che si voleva |

## Esercizio: Decidere, sbagliare, correggere

I mattoni del reinforcement learning, piccoli e verificabili a mano.

- **`ucb_choice`** sceglie tra più opzioni, dando un bonus a quelle provate poco. *Suggerimento: le opzioni mai provate vengono prima di tutte.*
- **`discounted_return`** riassume una partita in un numero. *Suggerimento: parti dall'ultimo premio e torna indietro: `G = r + gamma * G`.*
- **`value_iteration`** calcola quanto vale ogni stato quando le regole sono note. *Suggerimento: a ogni giro usa i valori del giro precedente per tutti gli stati.*
- **`q_update`** corregge una casella della tabella dopo una mossa. *Suggerimento: se la partita è finita, il futuro vale zero.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 35
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Una casella di $Q$ vale 2. Il robot fa quella mossa, riceve −1 e finisce in una cella la cui azione migliore vale 6. Con $\alpha = 0{,}1$ e $\gamma = 0{,}95$, quanto vale dopo? *Suggerimento: la sorpresa è $-1 + 5{,}7 - 2$.*
2. **Un robot impaziente.** Ripeti il passo 3 sul pavimento bagnato con `gamma=0.5`. Rinuncia al giro largo? *Suggerimento: un premio di 10 tra sei mosse oggi vale 0,16, ma una caduta è una minaccia che può capitare alla mossa dopo.*
3. **La trattoria che cambia cuoco.** Al giorno 500 la migliore diventa la peggiore. Quale strategia se ne accorge prima? *Suggerimento: dentro `lunches`, cambia `liked` a metà. Poi prova a far "dimenticare" i pranzi vecchi, moltiplicando `good` e `visits` per 0,99 ogni giorno.*
4. **Il fioraio al sabato.** Un giorno su sette i clienti sono in media 12. Aggiungi il giorno della settimana allo stato e misura quanto si guadagna in più. *Suggerimento: `Q` diventa una tabella a tre dimensioni, e `SPACE` va aumentato.*

**Hai finito quando** hai scelto una decisione ripetuta che conosci bene, hai scritto stato, azioni e premio su un foglio, hai trovato almeno un modo furbo di ingannare quel premio, e hai un agente che batte in simulazione la regola semplice che useresti oggi, su cinque seed diversi.

## Mettiti alla prova

**1. In che cosa il reinforcement learning è diverso dall'imparare da esempi con la risposta giusta?**

- **A.** Usa sempre reti neurali più grandi
- **B.** Riceve un voto su quello che ha fatto, non la mossa che avrebbe dovuto fare
- **C.** Non ha bisogno di nessun dato

<details>
<summary>Risposta</summary>

**B.** Sa che è andata male, ma non che cosa avrebbe dovuto fare. Per questo deve provare.

</details>

**2. La strategia "prova tutte le trattorie una volta, poi vai sempre nella migliore" si blocca su quella sbagliata quasi una volta su due. Perché?**

- **A.** Un solo pranzo dice poco, e non torna mai a controllare
- **B.** Le trattorie cambiano nel tempo
- **C.** Cinque trattorie sono troppe

<details>
<summary>Risposta</summary>

**A.** Se la migliore ti capita in una giornata storta, senza esplorazione non lo scopri più.

</details>

**3. Che cosa dice l'equazione di Bellman?**

- **A.** Il premio cresce sempre con il tempo
- **B.** Il valore di una posizione è il premio della prossima mossa più il valore scontato di dove arrivi
- **C.** La mossa migliore è quella con il premio immediato più alto

<details>
<summary>Risposta</summary>

**B.** Così non serve guardare fino alla fine: basta sapere quanto vale il passo dopo.

</details>

**4. Dai al robot 5 punti ogni volta che si avvicina alla ricarica, e lui va avanti e indietro senza mai arrivare. Qual è il problema?**

- **A.** Ha imparato male, serve più training
- **B.** Il premio descrive una cosa diversa da quella che volevi
- **C.** Il pavimento è troppo scivoloso

<details>
<summary>Risposta</summary>

**B.** Il robot fa esattamente quello che paghi. Più training lo rende solo più bravo a sfruttare l'errore.

</details>

**5. Quando basta un bandit, senza Q-learning?**

- **A.** Quando la scelta di oggi non cambia la situazione di domani
- **B.** Quando le azioni sono più di due
- **C.** Quando il premio è un numero negativo

<details>
<summary>Risposta</summary>

**A.** Scegliere una trattoria non cambia le altre. Comprare rose invece cambia il frigo di domani.

</details>

## Per approfondire

- [Sutton & Barto: Reinforcement Learning, An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- [OpenAI Spinning Up: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
- [DeepMind: Specification gaming](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)

---

[← 34. Sistemi di raccomandazione: scegliere che cosa mostrare](../../06-language-models-and-recommendations/34-recommenders-ranking/README.it.md) &nbsp;·&nbsp; [36. Reinforcement learning con le reti neurali →](../36-deep-rl/README.it.md)
