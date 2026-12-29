[ML Engineer from scratch](../../../README.it.md) / [Reinforcement learning](../README.it.md)

# Reinforcement learning con le reti neurali

Una scopa in equilibrio su un carrello, e una rete neurale che impara a non farla cadere. Costruisci DQN, policy gradient e PPO, poi insegni all'agente i gusti di una persona a partire da 300 confronti: la stessa idea con cui si raffinano gli LLM.

[English](README.md) · Italiano &nbsp;|&nbsp; 190 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/36-deep-rl/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/deep-rl)

## A cosa serve

Prova a tenere una scopa in equilibrio sul palmo della mano. All'inizio cade subito. Dopo un po' ci riesci, e se qualcuno ti chiede come fai non sai spiegarlo: "sposto la mano dove serve".

Nella lezione precedente l'agente teneva tutto in una **tabella**, con una riga per ogni situazione. Il magazzino aveva 18 celle libere, il frigo del fioraio 16 livelli. Qui non si può. La scopa può essere inclinata di 1 grado, di 1,01, di 1,013: le situazioni sono infinite, e nessuna si ripete mai identica.

Serve qualcosa che, davanti a uno stato mai visto, sappia rispondere **per somiglianza**. Le reti neurali fanno proprio questo. Reinforcement learning più reti neurali si chiama **deep reinforcement learning**.

![La scopa sul carrello, e i quattro numeri che l'agente vede](figures/broom.it.svg)

*La linea tratteggiata è la verticale: l'inclinazione si misura da lì.*

La scopa sta su un carrello. Cinquanta volte al secondo l'agente vede quattro numeri e sceglie: spinta a destra o spinta a sinistra. La partita finisce se la scopa si inclina oltre 12 gradi, se il carrello esce dalla pista, oppure dopo 10 secondi: in quel caso ha vinto.

È il problema con cui tutti cominciano, e basta a mostrare come funzionano davvero questi algoritmi, difetti compresi. In questa lezione:

- costruisci la fisica della scopa, in venti righe;
- alleni tre algoritmi: **DQN**, **REINFORCE** e **PPO**;
- scopri che cosa succede quando il mondo vero è un po' diverso dal simulatore;
- insegni all'agente una cosa che nessuna formula dice, **che cosa piace a una persona**, ed è il ponte verso i modelli linguistici.

Ti servono la lezione precedente, il training loop in PyTorch e la cross-entropy.

## Come funziona

### Il premio, e che cosa vuol dire "valore"

Teniamo il premio più semplice possibile: **−1 quando la scopa cade, 0 in tutti gli altri istanti**. Con lo sconto $\gamma = 0{,}99$, una caduta tra $k$ decisioni oggi vale

$$
V = -0{,}99^{\,k}
$$

Quindi il valore si legge come un allarme. Se vale −1 sta cadendo adesso. Se vale −0,6 la caduta è prevista tra 50 decisioni, cioè tra un secondo. Se vale 0 non è in vista nessuna caduta.

### Prima strada: una rete al posto della tabella

**DQN** (*deep Q-network*) è il Q-learning che conosci, con una rete che riceve i quattro numeri e risponde con due: quanto vale spingere a sinistra e quanto a destra. Al posto della correzione di una casella c'è una loss, l'errore quadratico rispetto a quello che suggerisce Bellman:

$$
\text{loss} = \Big( r + \gamma \max_{a'} Q_{\text{lenta}}(s', a') - Q(s, a) \Big)^2
$$

Rispetto alla tabella ci sono due aggiunte, nate perché le reti sono più fragili.

- **Il diario** (*replay buffer*). L'agente scrive ogni esperienza in un quaderno e studia 128 righe pescate a caso. Se studiasse solo gli ultimi istanti, tutti uguali tra loro, dimenticherebbe il resto.
- **La copia lenta** (*target network*). L'obiettivo della formula contiene la rete stessa: è come mirare a un bersaglio che si muove ogni volta che ti muovi tu. Allora si calcola con una seconda rete, $Q_{\text{lenta}}$, che insegue la prima dell'1% per volta.

### Seconda strada: imparare direttamente la mossa

DQN impara quanto valgono le mosse, e poi sceglie la migliore. Ma si può saltare il passaggio: una rete che riceve lo stato e dà **la probabilità di ogni mossa**. È la policy, scritta come rete.

Come si allena, se non sappiamo la mossa giusta? Si gioca, si guarda com'è andata, e poi:

- le mosse seguite da qualcosa di buono diventano **più probabili**;
- quelle seguite da qualcosa di brutto **meno probabili**.

$$
\text{loss} = -\,\frac{1}{N}\sum_{t} \ln \pi(a_t \mid s_t) \cdot G_t
$$

- $\pi(a_t \mid s_t)$ è la probabilità che la policy dava alla mossa fatta;
- $G_t$ è il ritorno: tutto quello che è successo dopo, scontato;
- $N$ è il numero di mosse.

Togli $G_t$ e riconosci la cross-entropy: è come se la mossa fatta fosse "la risposta giusta". $G_t$ le dà un peso. Con $G = 0$ (nessuna caduta) non cambia niente. Con $G = -0{,}9$ (è caduta poco dopo) il segno si ribalta, e quella mossa viene scoraggiata.

Questo è il **policy gradient**, e la versione più semplice si chiama **REINFORCE**. È onesto ma grezzo: se la scopa cade, la colpa va a **tutte** le mosse degli ultimi istanti, anche a quelle che stavano per salvarla.

### Terza strada: un attore e un critico

Per dare la colpa con più precisione serve un secondo parere. Si usano due reti:

- l'**actor**, l'attore, sceglie le mosse: è la policy;
- il **critic**, il critico, guarda la situazione e dice quanto vale, $V(s)$.

![Il critico giudica la posizione prima e dopo la mossa](figures/surprise.it.svg)

*Più la barra è corta, più la caduta è lontana.*

La mossa si giudica dalla **sorpresa**: com'era la situazione prima, com'è adesso.

$$
\delta_t = r_t + \gamma\, V(s_{t+1}) - V(s_t)
$$

Se si passa da −0,5 a −0,2 senza cadere, la sorpresa è $0 + 0{,}99 \times (-0{,}2) + 0{,}5 = +0{,}30$. Meglio del previsto: quella mossa va fatta più spesso, anche se la scopa è ancora in pericolo. Sommando le sorprese degli istanti successivi, sempre più scontate, si ottiene il **vantaggio** (*advantage*).

### Il freno di PPO

Resta uno spreco. REINFORCE usa ogni partita per un solo aggiornamento, poi la butta: dopo l'aggiornamento la policy è cambiata, e quei dati descrivono come giocava **prima**.

**PPO** (*proximal policy optimization*) rilegge gli stessi dati più volte, qui otto, ma con un freno. Per ogni mossa calcola quanto è cambiata la sua probabilità:

$$
\rho = \frac{\pi_{\text{nuova}}(a \mid s)}{\pi_{\text{vecchia}}(a \mid s)}
\qquad
\text{guadagno} = \min\big(\rho A,\; \text{clip}(\rho,\, 0{,}8,\, 1{,}2)\, A\big)
$$

$A$ è il vantaggio, e $\text{clip}$ blocca $\rho$ tra 0,8 e 1,2.

![Il freno di PPO, per una mossa andata bene](figures/clip.it.svg)

*Con un vantaggio di 1. In grigio, quello che succederebbe senza freno.*

Se una mossa buona aveva probabilità 0,60 e ora ne ha 0,75, il rapporto è 1,25: oltre 1,2 non si guadagna più niente, quindi la rete smette di spingere in quella direzione. **Passi piccoli e tanti, invece di uno grande e rischioso.**

PPO è robusto e perdona parecchio, ed è per questo che è diventato la scelta di partenza in tantissimi progetti, dai robot ai modelli linguistici.

## Scriviamo il codice

### Passo 1: la scopa

`Brooms` simula molte scope insieme, così si raccoglie esperienza più in fretta. Le tre righe al centro sono le leggi della fisica per un'asta su un carrello: da una spinta ricavano le due accelerazioni. Non serve capirle per seguire il resto, all'agente non le diciamo nemmeno.

`step` restituisce la situazione dopo la mossa, chi è caduto e chi ha finito la partita. `seconds` è il nostro voto: quanti secondi la scopa resta su, in media su 100 partite.

```python
import numpy as np, torch
from torch import nn
torch.manual_seed(0); torch.set_num_threads(1)

class Brooms:
    """Many brooms, each standing on its own cart. State: position, speed, lean, turning speed"""
    def __init__(self, n, delay=0, seed=0):
        self.n, self.half, self.rng = n, 0.5, np.random.default_rng(seed)
        self.s, self.age = self.fresh(n), np.zeros(n, int)
        self.past = [self.s] * (delay + 1)
    def fresh(self, n): return self.rng.uniform(-0.05, 0.05, (n, 4))
    def look(self): return self.past[0]                    # a slow camera shows the past
    def step(self, push_right):
        x, v, a, w = self.s.T
        force = np.where(push_right, 10.0, -10.0)          # newtons, to the right or to the left
        pull = (force + 0.1 * self.half * w ** 2 * np.sin(a)) / 1.1
        turn = (9.8 * np.sin(a) - np.cos(a) * pull) / (
            self.half * (4 / 3 - 0.1 * np.cos(a) ** 2 / 1.1))
        push = pull - 0.1 * self.half * turn * np.cos(a) / 1.1
        self.s = np.c_[x + 0.02 * v, v + 0.02 * push, a + 0.02 * w, w + 0.02 * turn]
        self.age += 1
        fell = (abs(self.s[:, 0]) > 2.4) | (abs(self.s[:, 2]) > 0.21)    # off the track, or 12 deg
        done, after = fell | (self.age >= 500), self.s.copy()
        self.s[done], self.age[done] = self.fresh(done.sum()), 0
        self.past = [*self.past[1:], self.s]
        return after, fell, done                           # 50 decisions a second, 10 seconds

def seconds(policy, delay=0, n=100):
    """How long the broom stays up, on average, over 100 games"""
    env, up, alive = Brooms(n, delay, seed=99), np.zeros(n), np.ones(n, bool)
    for _ in range(500):
        up += alive
        alive &= ~env.step(policy(env.look()))[2]
    return up.mean() / 50

coin = np.random.default_rng(1)
print(f"at random                    {seconds(lambda s: coin.random(len(s)) < 0.5):5.2f} seconds")
print(f"push towards where it leans  {seconds(lambda s: s[:, 2] > 0):5.2f} seconds")
```
```text
at random                     0.44 seconds
push towards where it leans   0.83 seconds
```

A caso, la scopa dura meno di mezzo secondo. Anche l'idea più ovvia, spingere dalla parte in cui pende, non arriva a un secondo: corregge troppo e la fa oscillare.

### Passo 2: DQN

Il ciclo è quello del Q-learning: guarda, scegli (a volte a caso), scrivi nel diario, studia. Il voto viene stampato dieci volte durante il training, che dura 24.000 decisioni: **8 minuti** di pratica con la scopa.

La lista `F` segna le cadute, e `torch.where` mette −1 come obiettivo in quei casi. Lo ripetiamo con due seed.

```python
def network(out):
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, out))
SCALE = torch.tensor([0.4, 0.5, 5.0, 0.5])                 # bring the four numbers near 1
def seen(states): return torch.as_tensor(np.asarray(states), dtype=torch.float32) * SCALE
def surest(net):                                           # a policy without random moves
    return lambda s: net(seen(s)).argmax(1).numpy() == 1

def dqn(diary=30_000, slow=0.01, steps=3000, n=8, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    env, Q, old, curve = Brooms(n, seed=seed), network(2), network(2), []
    old.load_state_dict(Q.state_dict())
    opt = torch.optim.Adam(Q.parameters(), 1e-3)
    S, A, N, F = np.zeros((diary, 4)), np.zeros(diary, int), np.zeros((diary, 4)), np.zeros(diary)
    for t in range(steps):
        s, epsilon = env.s.copy(), max(0.05, 1 - t / 1000)
        a = np.where(rng.random(n) < epsilon, rng.integers(2, size=n), surest(Q)(s))
        after, fell, _ = env.step(a == 1)
        i = np.arange(t * n, t * n + n) % diary            # when it is full, the oldest pages go
        S[i], A[i], N[i], F[i] = s, a, after, fell
        j = rng.integers(min(diary, t * n + n), size=128)  # 128 memories, at random
        with torch.no_grad(): later = old(seen(N[j])).max(1).values
        down = torch.as_tensor(F[j], dtype=torch.float32)
        target = torch.where(down == 1, -1.0, 0.99 * later)              # Bellman: -1 if it fell
        guess = Q(seen(S[j])).gather(1, torch.as_tensor(A[j])[:, None])[:, 0]
        loss = ((guess - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        for o, q in zip(old.parameters(), Q.parameters()): o.data.lerp_(q.data, slow)
        if t % 300 == 299: curve.append(seconds(surest(Q)))
    return Q, curve

for seed in (0, 1): print("DQN      ", *[f"{up:4.1f}" for up in dqn(seed=seed)[1]])
```
```text
DQN        4.0  3.9  4.1  3.0  2.1  2.6  3.1 10.0 10.0  3.9
DQN        3.3  9.8  2.5  2.4  4.2  5.7  6.1  8.4 10.0 10.0
```

Arriva a 10 secondi, il massimo. Ma guarda la prima riga: 10, 10, e poi **3,9**. Ha imparato e poi ha disimparato, in meno di un minuto.

Non è un errore nel codice. Quando la scopa è quasi dritta, le due mosse valgono quasi uguale, e basta un piccolo spostamento della rete per invertirle. Con DQN si fa sempre così: **si valuta spesso e si salva la copia migliore**, non l'ultima.

Una nota onesta sui trucchi. Ripetendo l'esperimento con sei seed si scopre questo. Senza il diario va un po' peggio, come previsto. Senza la copia lenta, qui, va addirittura **meglio**: 6,7 secondi in media contro 4,7. La copia lenta è nata per problemi molto più difficili, come i videogiochi. Quando leggi "è indispensabile", chiediti sempre: indispensabile dove?

### Passo 3: REINFORCE

Ora la rete dà probabilità, e la mossa si **estrae** da quelle. Non serve più $\varepsilon$: finché la rete è incerta, esplora da sola. `play` gioca 200 decisioni con 16 scope e annota tutto; poi il ritorno si calcola andando all'indietro dall'ultima mossa.

```python
def play(net, env, turns):
    """Draws every move from the network's probabilities, and writes everything down"""
    pages = []
    for _ in range(turns):
        s = seen(env.look())
        with torch.no_grad(): chances = torch.distributions.Categorical(logits=net(s))
        a = chances.sample()
        after, fell, done = env.step(a.numpy() == 1)
        page = s, a, chances.log_prob(a), seen(after), fell, done
        pages.append([torch.as_tensor(p) for p in page])
    return [torch.stack(column) for column in zip(*pages)]

def log_prob(net, S, A): return torch.distributions.Categorical(logits=net(S)).log_prob(A)

def reinforce(rounds=40, n=16, turns=200, seed=0):
    torch.manual_seed(seed)
    env, net, curve = Brooms(n, seed=seed), network(2), []
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for r in range(rounds):
        S, A, _, _, fell, done = play(net, env, turns)
        G, after = torch.zeros(turns, n), torch.zeros(n)
        for t in reversed(range(turns)):                   # the return, from the last move back
            after = torch.where(fell[t], -1.0, 0.99 * after * ~done[t])
            G[t] = after
        loss = -(log_prob(net, S, A) * G).mean()           # moves before a fall: less likely
        opt.zero_grad(); loss.backward(); opt.step()
        if r % 4 == 3: curve.append(seconds(surest(net)))
    return net, curve

for seed in (0, 1): print("REINFORCE", *[f"{up:4.1f}" for up in reinforce(seed=seed)[1]])
```
```text
REINFORCE  0.7  3.3  3.0  4.7  9.7  5.5  4.4  6.2 10.0 10.0
REINFORCE  0.2  3.3  3.1  9.9  9.7  5.5 10.0 10.0 10.0 10.0
```

Metà del codice, e il risultato finale è più stabile. Però ha richiesto 128.000 decisioni, cioè **43 minuti** di pratica, più di cinque volte DQN: ogni partita viene usata una volta sola.

### Passo 4: PPO

Tre blocchi: gioca, calcola le sorprese con il critico, rileggi otto volte gli stessi appunti con il freno. Il numero 0,95 accanto a 0,99 regola quanto lontano sommare le sorprese.

```python
def ppo(rounds=10, n=16, turns=200, seed=0, clip=0.2, epochs=8, bonus=None):
    torch.manual_seed(seed)
    env, actor, critic, curve = Brooms(n, seed=seed), network(2), network(1), []
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], 1e-3)
    for r in range(rounds):
        S, A, before, N, fell, done = play(actor, env, turns)
        reward = -fell.float() + (bonus(N) if bonus else 0)
        with torch.no_grad(): V, V_next = critic(S)[..., 0], critic(N)[..., 0]
        surprise = reward + 0.99 * V_next * ~fell - V      # better or worse than expected?
        better, later = torch.zeros(turns, n), torch.zeros(n)
        for t in reversed(range(turns)):                   # add up the surprises that follow
            later = surprise[t] + 0.99 * 0.95 * later * ~done[t]
            better[t] = later
        goal = (better + V).flatten()
        S, A, before = S.flatten(0, 1), A.flatten(), before.flatten()
        better = ((better - better.mean()) / (better.std() + 1e-6)).flatten()
        for _ in range(epochs):                            # the same pages, read eight times
            for j in torch.randperm(turns * n).split(400):
                ratio = (log_prob(actor, S[j], A[j]) - before[j]).exp()
                gain = torch.min(ratio * better[j], ratio.clamp(1 - clip, 1 + clip) * better[j])
                loss = -gain.mean() + ((critic(S[j])[:, 0] - goal[j]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        curve.append(seconds(surest(actor)))
    return actor, curve

for seed in (0, 1):
    actor, curve = ppo(seed=seed)
    print("PPO      ", *[f"{up:4.1f}" for up in curve])
```
```text
PPO        5.9  4.4  6.6  9.2  9.8 10.0 10.0 10.0 10.0 10.0
PPO        4.7  9.9  6.8  7.0  8.5 10.0 10.0 10.0 10.0 10.0
```

![Secondi in equilibrio e minuti di pratica: tre tentativi per ogni metodo](figures/practice.it.svg)

*Le scale orizzontali sono diverse: REINFORCE si allena per molto più tempo.*

A metà training, dopo circa 6 minuti di pratica, la scopa sta su 10 secondi, e **ci resta**. Guarda le tre linee di ogni grafico: con PPO vanno d'accordo, con DQN ognuna fa una storia a sé. Nel reinforcement learning questa affidabilità conta quanto il risultato.

### Passo 5: il mondo vero arriva in ritardo

Nel simulatore l'agente vede la scopa in tempo reale. Una telecamera vera impiega qualche centesimo di secondo a mandare l'immagine. Proviamo l'agente PPO con ritardi crescenti, senza riaddestrarlo, accanto a una regola scritta a mano: `one_line` pesa i quattro numeri, li somma e guarda il segno.

```python
delays = range(8)
print("the camera is late by, ms ", *[f"{20 * d:4d}" for d in delays])
def one_line(s): return s @ [0.05, 0.1, 1.0, 0.3] > 0      # written by hand, no training
for name, policy in (("PPO", surest(actor)), ("one line, by hand", one_line)):
    print(f"{name:26s}", *[f"{seconds(policy, d):4.1f}" for d in delays])
```
```text
the camera is late by, ms     0   20   40   60   80  100  120  140
PPO                        10.0 10.0 10.0 10.0  1.2  0.4  0.2  0.2
one line, by hand          10.0 10.0 10.0 10.0 10.0  1.5  0.2  0.2
```

![Lo stesso agente, con una telecamera che arriva in ritardo](figures/late.it.svg)

*Ogni barra è la media di 100 partite.*

Fino a 60 millesimi di secondo è perfetto. A 80 crolla. **Nessun peggioramento graduale che ti avvisi**: funziona, funziona, funziona, cade. È il cosiddetto *sim-to-real gap*, la distanza tra il simulatore e la realtà.

E c'è la seconda riga. Una formula di una riga, senza training, regge quanto PPO e sopporta anche un ritardo in più. Per una scopa su un carrello la soluzione si conosce da decenni. Abbiamo usato il reinforcement learning per impararlo, non perché servisse.

### Passo 6: insegnare che cosa piace

Quando serve davvero? Quando la formula **non la sa scrivere nessuno**. Una persona guarda la scopa e pensa: "così mi piace di più". Non sa dirti perché, ma messa davanti a due filmati sa scegliere.

Allora facciamo così:

1. mostriamo 300 coppie di filmati da mezzo secondo e chiediamo ogni volta quale preferisce;
2. addestriamo un **giudice** (*reward model*), una rete che dà un voto a ogni situazione;
3. usiamo quel voto come premio per PPO.

Il giudice impara con un'idea semplice: se la persona ha preferito il filmato 1, il suo voto deve essere più alto.

$$
P(1 \text{ preferito a } 2) = \frac{1}{1 + e^{-(v_1 - v_2)}}
$$

È la sigmoide della regressione logistica applicata alla **differenza** tra i due voti $v_1$ e $v_2$. Con voti pari la probabilità è 50%, con 2 punti di vantaggio è 88%. La formula porta il nome di Bradley e Terry.

Nella simulazione la persona preferisce la scopa un metro a destra del centro, magari perché è seduta lì. `taste` contiene questo segreto, e il giudice non lo vede mai: vede solo le scelte.

```python
def place(policy, n=100):
    """Where the cart is, on average, in metres from the centre (positive: to the right)"""
    env, x = Brooms(n, seed=99), []
    for _ in range(500): x.append(env.step(policy(env.look()))[0][:, 0])
    return np.mean(x[100:])

torch.manual_seed(0)
stage = Brooms(200, seed=5)
stage.s[:, 0] = np.linspace(-2, 2, 200)                   # clips from every part of the track
clips = play(actor, stage, 25)[3].transpose(0, 1)          # 200 clips, half a second each
one, two = torch.randint(200, (2, 300))                    # 300 times: "which one do you prefer?"
def taste(c): return -3 * (c[..., 0] / 0.4 - 1).abs().mean(1)            # hidden from the judge
prefers_one = (torch.rand(300) < torch.sigmoid(taste(clips[one]) - taste(clips[two]))).float()

judge = network(1)
opt = torch.optim.Adam(judge.parameters(), 1e-3, weight_decay=1e-3)
for _ in range(200):
    gap = judge(clips[one]).mean((1, 2)) - judge(clips[two]).mean((1, 2))
    loss = nn.functional.binary_cross_entropy_with_logits(gap, prefers_one)
    opt.zero_grad(); loss.backward(); opt.step()
agree = ((gap > 0) == (prefers_one == 1)).float().mean()
print(f"the judge agrees with the person {agree:.0%} of the time")

def harsh(N):                                              # almost always below zero
    with torch.no_grad(): return 0.02 * judge(N)[..., 0]
def kind(N): return 0.02 * torch.sigmoid(harsh(N) / 0.02)  # the same tastes, from 0 to 0.02

agents = {"do not fall": actor, "+ harsh judge": ppo(12, bonus=harsh)[0],
          "+ kind judge": ppo(48, bonus=kind)[0]}
for name, net in agents.items():
    print(f"{name:14s} up {seconds(surest(net)):4.1f} seconds, at {place(surest(net)):+.2f} m")
```
```text
the judge agrees with the person 87% of the time
do not fall    up 10.0 seconds, at -0.06 m
+ harsh judge  up  0.9 seconds, at -0.01 m
+ kind judge   up 10.0 seconds, at +0.85 m
```

![Da 300 confronti a un voto per ogni posizione](figures/judge.it.svg)

*Il voto migliore è stato messo a zero in entrambe le curve, per poterle confrontare.*

Il giudice ha ricostruito il gusto della persona: il massimo è proprio intorno a 1 metro. Non lo ha copiato alla perfezione, ma l'ordine è giusto.

Ora le tre righe finali.

- **Solo "non cadere"**: resta vicino al centro.
- **Con il giudice severo**: dura **0,9 secondi**. I suoi voti sono quasi sempre negativi, quindi ogni istante in piedi costa. Cadere costa 1 punto, una volta sola. L'agente ha fatto i conti, e gli conviene cadere subito.
- **Con il giudice gentile**: stessi gusti, ma voti trasformati in numeri tra 0 e 0,02. Sta su 10 secondi e va a mettersi a 0,85 metri dal centro, quasi dove voleva la persona.

Tra il secondo caso e il terzo non è cambiato il gusto, solo la scala dei numeri. È lo stesso reward hacking del robot che andava avanti e indietro. Con altri seed la posizione finale cambia un po', in genere tra 0,4 e 0,9 metri.

Per eseguirlo: `python learn.py run 36`.

## In produzione

### Dalla scopa ai modelli linguistici

Il passo 6, in grande, si chiama **RLHF** (*reinforcement learning from human feedback*), ed è uno dei modi con cui un modello che sa solo continuare un testo diventa un assistente.

| La scopa | Un modello linguistico |
|---|---|
| Stato: quattro numeri | Il testo scritto fin qui |
| Azione: destra o sinistra | Il prossimo token, tra decine di migliaia |
| Partita: fino a 10 secondi | Una risposta intera |
| 300 coppie di filmati | Molte migliaia di coppie di risposte |
| Giudice: "un metro a destra" | Giudice: "chiara, corretta, gentile" |
| Trucco: cadere subito | Trucco: risposte lunghe, sicure di sé, adulatorie |

C'è una differenza importante. L'LLM parte **già bravo**, e il rischio è rovinarlo inseguendo i voti del giudice. Per questo si aggiunge una penalità quando si allontana troppo dal modello di partenza: è la stessa idea del freno di PPO.

Due parenti che incontrerai spesso:

- **DPO** salta il giudice e la parte di gioco, e impara direttamente dalle coppie. È quello citato nella lezione su LoRA.
- **GRPO** fa a meno del critico: genera un gruppo di risposte alla stessa domanda e premia quelle migliori della media del gruppo. Si usa molto quando il voto si può calcolare, per esempio "il risultato del problema è giusto?".

### Le librerie

Nessuno riscrive PPO in produzione. L'ambiente si descrive con **Gymnasium**, lo standard di fatto, e l'algoritmo si prende da **Stable-Baselines3**:

```python
# pip install gymnasium stable-baselines3
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

env = make_vec_env("CartPole-v1", n_envs=16, seed=0)      # our broom, already made
model = PPO("MlpPolicy", env, verbose=1, seed=0)
model.learn(total_timesteps=100_000)

mean, spread = evaluate_policy(model, gym.make("CartPole-v1"), n_eval_episodes=100)
print(mean, spread)                                       # 500 is the maximum: ten seconds
model.save("broom")
```

Per un problema tuo scrivi una classe con due metodi: `reset`, che comincia una partita, e `step`, che riceve l'azione e restituisce stato, premio e fine. Come `Brooms`.

### Quale algoritmo

| Situazione | Da dove partire |
|---|---|
| Non sai, e hai un simulatore veloce | PPO |
| Poche azioni, simulatore lento | DQN, che riusa i dati |
| Azioni continue: angoli, forze, quantità | SAC, che riusa i dati e tiene viva l'esplorazione |
| Hai solo dati già registrati, niente simulatore | Offline reinforcement learning, con molta cautela |
| Regole note e pianificazione: scacchi, percorsi | Ricerca ad albero, come in AlphaZero, o ottimizzazione |
| Conosci la fisica e i conti sono semplici | Teoria del controllo |

### Dal simulatore al mondo

Il passo 5 mostra il problema più comune. I rimedi che funzionano:

- **misura il mondo prima**: ritardi, attriti, rumore dei sensori. Il ritardo si misurava in un pomeriggio;
- **varia il simulatore**: ogni partita con peso, lunghezza e attrito diversi, così l'agente non si abitua a un mondo solo. Si chiama *domain randomization*;
- **aggiungi allo stato quello che manca**: con un ritardo, servono anche le ultime mosse fatte;
- **metti un guardiano**: una regola semplice che prende il comando se la situazione esce dai limiti.

### Prima di scegliere il reinforcement learning

Tre domande. Se una risposta è no, cerca un'altra strada.

1. Posso fare centinaia di migliaia di tentativi senza far male a nessuno?
2. So scrivere un premio che, preso alla lettera, dia quello che voglio?
3. Ho già provato una regola semplice, e non basta?

## Errori tipici

**Tieni l'ultimo modello invece del migliore.** Con DQN l'ultimo può valere 3,9 secondi quando il migliore ne valeva 10. Valuta a intervalli fissi e salva la copia migliore.

**Confronti due algoritmi con un solo seed.** Le tre linee rosse del grafico vengono dallo stesso codice. Con un seed solo puoi dimostrare quello che vuoi. Usane almeno cinque.

**I premi hanno una scala sbagliata.** Voti sempre negativi insegnano a finire in fretta, voti sempre positivi a non finire mai. Scrivi quanto rende la strategia più pigra, e confrontala con quella che vuoi.

**Confondi "è caduta" con "è finito il tempo".** Se la partita si ferma al decimo secondo, la scopa era ancora in piedi. Segnarla come caduta insegna una cosa falsa. Nel codice `fell` e `done` sono separati apposta.

**Ti fidi del punteggio del giudice.** Il giudice è un modello, e l'agente cerca i suoi errori. Se il voto sale ma le persone sono meno contente, è il giudice a essere stato ingannato.

**Dimentichi di mettere i numeri sulla stessa scala.** L'inclinazione arriva a 0,2, la posizione a 2,4. Senza `SCALE` la rete vede quasi solo la posizione, che è la meno urgente.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Deep reinforcement learning | Reinforcement learning con una rete al posto della tabella |
| DQN | Una rete che stima quanto vale ogni azione |
| Replay buffer | Il diario delle esperienze, da cui si studia a caso |
| Target network | La copia lenta della rete, usata per calcolare l'obiettivo |
| Policy gradient | Rendere più probabili le mosse andate bene |
| REINFORCE | Il policy gradient più semplice, con il ritorno come peso |
| Actor e critic | Una rete sceglie la mossa, l'altra giudica la situazione |
| Advantage | Quanto una mossa è andata meglio del previsto |
| PPO | Rilegge gli stessi dati più volte, con un limite ai cambiamenti |
| Sim-to-real gap | La differenza tra il simulatore e la realtà |
| Domain randomization | Cambiare di continuo il simulatore durante il training |
| Reward model | Un modello che dà voti, imparati dai confronti di persone |
| RLHF | Raffinare un modello con le preferenze delle persone |

## Esercizio: I pezzi di PPO e di un giudice

Gli algoritmi moderni sono fatti di poche formule corte, facili da sbagliare. Scrivile una alla volta. Basta NumPy.

- **`ReplayBuffer`** è il diario: quando è pieno, sovrascrive le pagine più vecchie. *Suggerimento: la posizione della prossima riga è il numero di righe scritte modulo la capienza.*
- **`advantages`** somma le sorprese future, sempre più scontate. *Suggerimento: vai all'indietro. Una caduta azzera il valore dello stato dopo, la fine di una partita azzera la somma.*
- **`ppo_gain`** applica il freno. *Suggerimento: con un vantaggio negativo il minimo lavora al contrario, ma la formula non cambia.*
- **`preference_loss`** allena il giudice dai confronti. *Suggerimento: `np.logaddexp(0, -x)` calcola $\ln(1 + e^{-x})$ senza overflow.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 36
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Il critico dava −0,3 prima della mossa e −0,8 dopo, senza caduta. Quanto vale la sorpresa? La mossa va incoraggiata? E se la probabilità della mossa passa da 0,5 a 0,65, quanto vale $\rho$? *Suggerimento: $0 + 0{,}99 \times (-0{,}8) + 0{,}3$.*
2. **Salva la copia migliore.** Modifica `dqn` perché restituisca la rete con il voto più alto. Quanto cambia il risultato su cinque seed? *Suggerimento: `copy.deepcopy(Q.state_dict())` quando il voto migliora. Valuta poi con un seed diverso da 99, per non premiare la fortuna.*
3. **Ricordarsi le mosse.** Con 100 ms di ritardo l'agente non sa che cosa ha appena fatto. Aggiungi allo stato le ultime 5 spinte e riaddestra PPO con il ritardo. *Suggerimento: `network` passa da 4 a 9 ingressi; conviene tenere le mosse dentro `Brooms`, e restituirle con `look`.*
4. **Meno confronti.** Riprova il passo 6 con 30 confronti e poi con 1.000. Quando il giudice smette di essere utile? *Suggerimento: disegna il voto per ogni posizione prima di avviare PPO, ci vuole un secondo.*

**Hai finito quando** hai un ambiente tuo con `reset` e `step`, anche piccolo, un agente PPO che batte una regola scritta a mano su cinque seed, una prova con il simulatore modificato, e due righe che spiegano se il reinforcement learning serviva davvero.

## Mettiti alla prova

**1. Perché per la scopa non basta la tabella del Q-learning?**

- **A.** Le azioni sono troppe
- **B.** Gli stati sono infiniti: non capiterai quasi mai due volte esattamente nello stesso
- **C.** La tabella non può contenere numeri negativi

<details>
<summary>Risposta</summary>

**B.** Serve qualcosa che da uno stato mai visto sappia trarre una risposta sensata guardando quelli simili: una rete.

</details>

**2. In DQN, a che cosa serve il diario delle esperienze passate (replay buffer)?**

- **A.** A rendere il training più veloce saltando la rete
- **B.** A salvare il modello migliore
- **C.** A mescolare esperienze diverse, invece di studiare solo gli ultimi istanti, tutti simili tra loro

<details>
<summary>Risposta</summary>

**C.** Istanti vicini si somigliano. Studiare solo quelli fa dimenticare tutto il resto.

</details>

**3. Una mossa porta da un valore previsto di −0,5 a uno di −0,2, senza cadute. Che cosa fa l'actor?**

- **A.** Aumenta la probabilità di quella mossa in situazioni simili
- **B.** La diminuisce, perché il valore è ancora negativo
- **C.** Niente, finché la partita non finisce

<details>
<summary>Risposta</summary>

**A.** Conta il confronto con il previsto. La situazione è migliorata di circa 0,3.

</details>

**4. Che cosa limita PPO con il suo clip?**

- **A.** La lunghezza delle partite
- **B.** Il valore massimo dei premi
- **C.** Quanto la policy può guadagnare allontanandosi da quella che ha raccolto i dati

<details>
<summary>Risposta</summary>

**C.** I dati descrivono il gioco della policy vecchia. Se quella nuova è troppo diversa, non valgono più.

</details>

**5. Con il giudice severo, che dà quasi sempre voti negativi, l'agente lascia cadere la scopa in meno di un secondo. Perché?**

- **A.** Ogni istante in piedi costa, quindi finire subito conviene
- **B.** Il giudice non ha capito i gusti della persona
- **C.** Il training è stato troppo breve per imparare l'equilibrio

<details>
<summary>Risposta</summary>

**A.** Cadere costa 1 punto una volta sola. Restare in piedi ne costava di più.

</details>

## Per approfondire

- [Gymnasium: Cart Pole](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [OpenAI Spinning Up: Proximal Policy Optimization](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)

---

[← 35. Reinforcement learning: imparare provando](../35-rl-basics/README.it.md) &nbsp;·&nbsp; [37. Pipeline di training: dal notebook a un processo affidabile →](../../08-from-model-to-production/37-ml-pipelines/README.it.md)
