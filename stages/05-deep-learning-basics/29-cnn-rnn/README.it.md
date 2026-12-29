[ML Engineer from scratch](../../../README.it.md) / [Le basi del deep learning](../README.it.md)

# Reti convoluzionali e ricorrenti: immagini, segnali, sequenze

Una rete densa non sa che due pixel sono vicini, né che ieri viene prima di oggi. Costruisci le due famiglie che lo sanno, vedi dove funzionano, dove dimenticano, e quando sceglierle ancora oggi al posto di un transformer.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/29-cnn-rnn/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/cnn-rnn)

## A cosa serve

Un elettrocardiogramma è una fila di numeri, uno ogni pochi millesimi di secondo. Un cardiologo cerca una forma precisa: una punta stretta seguita da un'onda larga. Non gli importa se arriva al secondo 2 o al secondo 7.

Una rete densa, quella che hai costruito finora, non può ragionare così. Ha un peso per il valore numero 200 e un altro, del tutto indipendente, per il valore numero 201. Se durante il training la punta cadeva sempre al secondo 2, al secondo 7 non la riconoscerà. Dovrebbe imparare la stessa forma da capo per ogni posizione.

Molti dati hanno una struttura di questo tipo: immagini, audio, sensori, testi, prezzi. I **vicini contano**, e spesso conta anche **l'ordine**. Due famiglie di reti sono nate per sfruttarlo:

- le reti **convoluzionali** (CNN) cercano lo stesso schema in ogni posizione;
- le reti **ricorrenti** (RNN) leggono un elemento alla volta e tengono un appunto.

Oggi per il testo si usano i transformer. Queste due famiglie però sono ovunque nei telefoni, nelle fabbriche, negli ospedali, e molte idee dei modelli recenti vengono da qui. E ai colloqui le chiedono ancora.

## Come funziona

### La convoluzione: una lente che scorre

Prendi una manciata di numeri, il **kernel**. Appoggialo sull'inizio del segnale, moltiplica ogni numero per quello che sta sotto, somma. Poi spostati di uno e ripeti.

![Un kernel che scorre](figures/sliding.it.svg)

*Il kernel [-1, 1] calcola "questo meno il precedente": è verde dove il segnale sale, rosso dove scende.*

Per un segnale $x$ e un kernel $k$ lungo 3, il risultato in posizione $i$ è

$$y_i = k_1 x_i + k_2 x_{i+1} + k_3 x_{i+2}$$

È un prodotto scalare, ripetuto in ogni posizione con **gli stessi pesi**. I numeri del kernel non li scegli tu: li impara la rete. Un layer ha molti kernel, e ognuno produce un **canale**, cioè una mappa di dove ha trovato il suo schema.

Con le immagini è uguale: il kernel è un quadratino, per esempio 3×3, che scorre in orizzontale e in verticale.

### Vedere lontano

Un kernel da 3 vede tre valori. Ma un secondo layer guarda tre risultati del primo, e ognuno di loro ne aveva visti tre.

![Il receptive field](figures/field.it.svg)

*La zona dell'ingresso che influenza un'uscita si chiama receptive field, campo visivo.*

Per allargarlo in fretta si dimezza la dimensione tra un layer e l'altro, tenendo il valore più grande di ogni gruppetto. Si chiama **pooling**. Così i primi layer trovano bordi, quelli in mezzo forme, gli ultimi oggetti.

### La ricorrenza: un appunto che passa avanti

Una rete ricorrente legge un elemento alla volta. A ogni passo combina ciò che vede, $x_t$, con lo **stato** $h_{t-1}$, un vettore che riassume tutto ciò che ha letto prima:

$$h_t = \tanh(W x_t + U h_{t-1})$$

![Una rete ricorrente srotolata](figures/unrolled.it.svg)

*Non sono cinque reti: è la stessa, usata cinque volte. Funziona quindi con sequenze di qualsiasi lunghezza.*

### Il problema della memoria

Per arrivare in fondo, l'informazione sulla prima parola attraversa $U$ e la tangente iperbolica a ogni passo. Ogni volta si riduce un po'. Se a ogni passo ne resta l'80%, dopo 80 passi ne resta

$$0{,}8^{80} \approx 0{,}00000002$$

E poiché anche il gradiente fa la stessa strada al contrario, la rete **non può nemmeno imparare** che la prima parola era importante.

### I gate

La soluzione è non riscrivere tutto. Un **gate** è un numero tra 0 e 1, calcolato dalla rete stessa, che dice quanto dell'appunto va cambiato:

$$h_t = (1 - z_t) \cdot h_{t-1} + z_t \cdot \tilde{h}_t$$

Qui $\tilde{h}_t$ è il nuovo appunto proposto e $z_t$ è il gate. Con $z_t$ vicino a zero il vecchio stato passa quasi intatto. La versione più semplice si chiama **GRU**, quella più famosa **LSTM**, che tiene in più una memoria separata dallo stato.

## Scriviamo il codice

### Passo 1: due kernel sullo stesso segnale

Un battito cardiaco semplificato: tre picchi su una linea piatta. Un kernel misura i cambiamenti, l'altro fa la media di tre valori.

```python
import numpy as np

def slide(signal, kernel):
    """Put the kernel on every position, multiply and add"""
    k = len(kernel); return np.array([signal[i:i + k] @ kernel for i in range(len(signal) - k + 1)])

heart = np.zeros(20); heart[[4, 11, 18]] = 1.0; heart += 0.1      # three beats on a flat line
print("change:", slide(heart, np.array([-1.0, 1.0])).round(1))
print("average:", slide(heart, np.ones(3) / 3).round(1))
```
```text
change: [ 0.  0.  0.  1. -1.  0.  0.  0.  0.  0.  1. -1.  0.  0.  0.  0.  0.  1.
 -1.]
average: [0.1 0.1 0.4 0.4 0.4 0.1 0.1 0.1 0.1 0.4 0.4 0.4 0.1 0.1 0.1 0.1 0.4 0.4]
```

Il primo risultato vale 1 dove comincia ogni battito, ovunque si trovi, e ignora la linea di base. Il secondo smussa: è il modo più semplice di togliere il rumore. Due numeri diversi, due lavori diversi.

### Passo 2: due reti per le stesse cifre

Le cifre scritte a mano di scikit-learn sono quadratini di 8×8 pixel. Le mettiamo al centro di un foglio 14×14, poi prepariamo una rete densa e una convoluzionale.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

torch.manual_seed(0); rng = np.random.default_rng(0)
digits, y = load_digits(return_X_y=True)                         # 1,797 digits, 8 by 8 pixels
canvas = np.zeros((len(digits), 1, 14, 14), np.float32)          # put on a larger sheet
canvas[:, 0, 3:11, 3:11] = digits.reshape(-1, 8, 8) / 16
X, y = torch.tensor(canvas), torch.tensor(y)
train, test = slice(0, 1200), slice(1200, None)

dense = nn.Sequential(nn.Flatten(), nn.Linear(196, 64), nn.ReLU(), nn.Linear(64, 10))
conv = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14 -> 7
                     nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                     nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(32, 10))
count = lambda net: sum(p.numel() for p in net.parameters())
print(f"weights: dense {count(dense):,}, convolutional {count(conv):,}")
```
```text
weights: dense 13,258, convolutional 5,130
```

La convoluzionale ha meno della metà dei parametri. L'ultimo pezzo, `AdaptiveMaxPool2d(1)`, chiede a ogni canale: *hai trovato il tuo schema, da qualche parte?* La posizione viene dimenticata di proposito.

### Passo 3: spostare le cifre

Alleniamo tutte e due sulle cifre centrate. Poi le proviamo su quelle al loro posto e su quelle spostate di due pixel.

```python
def fit(net, x, y, steps=600, lr=3e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(steps):
        i = torch.randint(len(x), (64,)); loss = F.cross_entropy(net(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def right(net, x, y):
    with torch.no_grad(): return (net(x).argmax(1) == y).float().mean().item()

moved = torch.roll(X[test], (2, 2), (2, 3))                      # two pixels down and to the right
for name, net in (("dense", dense), ("convolutional", conv)):
    fit(net, X[train], y[train])
    print(f"{name:14} in place {right(net, X[test], y[test]):.0%}, "
          f"moved {right(net, moved, y[test]):.0%}")
```
```text
dense          in place 92%, moved 2%
convolutional  in place 95%, moved 86%
```

![La prova dello spostamento](figures/shift.it.svg)

*Due pixel. Una persona non se ne accorge nemmeno.*

La densa scende al 2%: peggio che tirare a caso, che darebbe il 10%. La convoluzionale resta all'86%. Non è perfetta, perché il pooling e i bordi del foglio lasciano comunque qualche traccia della posizione.

La differenza non viene da più dati o da più calcoli. Viene da un'**ipotesi messa nell'architettura**: lo stesso schema può comparire ovunque. Si chiama *inductive bias*. Se l'ipotesi è vera, risparmi moltissimi esempi. Se è falsa, per esempio in una tabella dove le colonne sono età, reddito e città, la convoluzione non ha senso.

### Passo 4: quanto vede?

`sees` calcola il receptive field di una pila di layer. Ogni layer aggiunge la larghezza del suo kernel, moltiplicata per i salti fatti prima.

```python
def sees(layers):
    """How many input pixels one output looks at. layers: (kernel, stride)"""
    size, jump = 1, 1
    for k, s in layers: size += (k - 1) * jump; jump *= s
    return size

print("one 3x3:", sees([(3, 1)]), "| five 3x3:", sees([(3, 1)] * 5),
      "| five 3x3, halving each time:", sees([(3, 1), (2, 2)] * 5))
```
```text
one 3x3: 3 | five 3x3: 11 | five 3x3, halving each time: 94
```

Cinque layer vedono 11 pixel. Dimezzando ogni volta ne vedono 94. Se l'oggetto da riconoscere è largo 200 pixel e la rete ne vede 11, nessun training la salverà: è il primo conto da fare quando una CNN non impara.

### Passo 5: la memoria che svanisce

Costruiamo la rete ricorrente semplice. Poi misuriamo quanto il risultato finale dipende dal primo simbolo e quanto dall'ultimo, guardando i gradienti.

```python
class RNN(nn.Module):
    """Reads one symbol at a time and keeps a note: the state"""
    def __init__(self, symbols, size):
        super().__init__(); self.new, self.old = nn.Linear(symbols, size), nn.Linear(size, size)

    def forward(self, x):                                        # x: (people, time, symbols)
        h = torch.zeros(len(x), self.old.out_features)
        for t in range(x.shape[1]): h = torch.tanh(self.new(x[:, t]) + self.old(h))
        return h

def influence(length, scale):
    """How much the first symbol still counts at the end: the gradient that reaches it"""
    torch.manual_seed(0); net = RNN(4, 32)
    with torch.no_grad(): net.old.weight.copy_(torch.linalg.qr(torch.randn(32, 32))[0] * scale)
    x = torch.randn(8, length, 4, requires_grad=True); net(x).pow(2).sum().backward()
    return (x.grad[:, 0].norm() / x.grad[:, -1].norm()).item()

for n in (5, 20, 80): print(f"{n:2} symbols: the first counts {influence(n, 1.0):.1e} of the last")
```
```text
 5 symbols: the first counts 1.5e-01 of the last
20 symbols: the first counts 2.0e-03 of the last
80 symbols: the first counts 4.7e-12 of the last
```

Con 5 simboli il primo conta un settimo dell'ultimo. Con 80 conta 0,000000000005: per la rete non è mai esistito.

### Passo 6: ricordare il primo simbolo

Un gioco crudele: vedi una sequenza di simboli a caso e alla fine devi dire qual era il **primo**. Tirando a caso si indovina il 25% delle volte. Proviamo la rete semplice e una GRU in due versioni: la seconda parte con i gate quasi chiusi, cioè all'inizio riscrive pochissimo.

```python
class GRU(nn.Module):
    """Two gates decide what to forget and how much to rewrite"""
    def __init__(self, symbols, size, start=-1.0):
        super().__init__(); self.gates = nn.Linear(symbols + size, 2 * size)
        self.note = nn.Linear(symbols + size, size); self.size = size
        nn.init.constant_(self.gates.bias, start)                # lower: rewrites less at first

    def forward(self, x):
        h = torch.zeros(len(x), self.size)
        for t in range(x.shape[1]):
            write, keep = torch.sigmoid(self.gates(torch.cat([x[:, t], h], 1))).chunk(2, 1)
            new = torch.tanh(self.note(torch.cat([x[:, t], keep * h], 1)))
            h = (1 - write) * h + write * new                    # a mix, not a replacement
        return h

def recall(n, length):
    """The first symbol is the answer, all the others are noise"""
    s = torch.randint(0, 4, (n, length)); return F.one_hot(s, 4).float(), s[:, 0]

def learn(cell, length, steps=400):
    torch.manual_seed(1); net = nn.Sequential(cell(4, 32), nn.Linear(32, 4))
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    for _ in range(steps):
        x, a = recall(64, length); loss = F.cross_entropy(net(x), a)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return right(net, *recall(1000, length))

cells = {"simple": RNN, "with gates": GRU, "with gates almost shut": lambda a, b: GRU(a, b, -3.0)}
for length in (5, 20, 40):
    print(f"{length:2} symbols:", {name: f"{learn(c, length):.0%}" for name, c in cells.items()})
```
```text
 5 symbols: {'simple': '100%', 'with gates': '100%', 'with gates almost shut': '100%'}
20 symbols: {'simple': '25%', 'with gates': '100%', 'with gates almost shut': '100%'}
40 symbols: {'simple': '25%', 'with gates': '26%', 'with gates almost shut': '100%'}
```

![Quanto in fretta svanisce la memoria](figures/fading.it.svg)

*Misurata prima del training. "1e-4" vuol dire un decimillesimo.*

La semplice si ferma prima dei 20 simboli. I gate arrivano a 20. A 40 funziona solo la versione che parte quasi chiusa.

La lezione è più sottile di "i gate risolvono il problema". I gate danno la **possibilità** di ricordare. Ma se all'inizio riscrivono un quarto dell'appunto a ogni passo, il gradiente svanisce comunque prima che la rete scopra che ricordare conviene. Il valore iniziale di un parametro decide che cosa si può imparare.

### Passo 7: una convoluzione sul tempo

C'è un modo di leggere una sequenza senza ricorrenza: una convoluzione che guarda **solo indietro**, con passi sempre più larghi. Si dice *causale* e *dilatata*.

```python
class Causal(nn.Module):
    """A convolution over time that looks only backwards, with wider and wider steps"""
    def __init__(self, size=16, depth=4):
        super().__init__(); self.layers = nn.ModuleList(
            nn.Conv1d(1 if i == 0 else size, size, 2, dilation=2 ** i) for i in range(depth))
        self.out = nn.Linear(size, 1)

    def forward(self, x):                                        # x: (examples, time)
        h = x[:, None]
        for i, layer in enumerate(self.layers): h = torch.relu(layer(F.pad(h, (2 ** i, 0))))
        return self.out(h[:, :, -1])[:, 0]

t = np.arange(4000)
load = np.sin(t / 24 * 2 * np.pi) + 0.5 * np.sin(t / 168 * 2 * np.pi) + rng.normal(0, 0.15, 4000)
load = torch.tensor(load, dtype=torch.float32)                   # hours, with a day and a week
W = load.unfold(0, 17, 1); past, future = W[:, :16], W[:, 16]    # 16 hours to guess the next
net = Causal(); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(500):
    i = torch.randint(3000, (64,)); loss = F.mse_loss(net(past[i]), future[i])
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): e = (net(past[3200:]) - future[3200:]).abs().mean().item()
same = (past[3200:, -1] - future[3200:]).abs().mean().item()
print(f"mean error: network {e:.3f}, 'same as now' {same:.3f}, "
      f"noise that nobody can guess {0.15 * np.sqrt(2 / np.pi):.3f}")
```
```text
mean error: network 0.144, 'same as now' 0.225, noise that nobody can guess 0.120
```

![Una convoluzione dilatata](figures/dilated.it.svg)

*Ogni layer raddoppia la distanza. Con quattro layer si vedono 16 istanti, con dieci più di mille.*

Il segnale imita un consumo elettrico: un ritmo giornaliero, uno settimanale, un po' di rumore. La rete sbaglia di 0,144. "Domani come adesso", la regola più banale, di 0,225. E il rumore da solo vale 0,120, quindi nessun modello al mondo potrebbe scendere sotto. **Conoscere questo pavimento** evita settimane di tentativi inutili.

A differenza di una RNN, qui tutti gli istanti si calcolano in parallelo, e su una GPU la differenza di velocità è enorme.

Per eseguirlo: `python learn.py run 29`.

## In produzione

### Con PyTorch

Non serve scrivere i cicli a mano. I layer pronti sono molto più veloci, perché girano in codice compilato.

```python
import torch
import torch.nn as nn

class Sensors(nn.Module):
    """Classifies recordings: a few convolutions shorten the signal, then a recurrent layer reads it"""
    def __init__(self, channels, classes, size=64):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(channels, size, 7, stride=2, padding=3), nn.BatchNorm1d(size), nn.ReLU(),
            nn.Conv1d(size, size, 5, stride=2, padding=2), nn.BatchNorm1d(size), nn.ReLU())
        self.rnn = nn.GRU(size, size, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * size, classes)

    def forward(self, x):                              # (examples, channels, time)
        h, _ = self.rnn(self.front(x).transpose(1, 2)) # (examples, time / 4, 2 * size)
        return self.out(h.mean(1))

net = Sensors(channels=6, classes=5)
print(net(torch.randn(8, 6, 500)).shape)               # torch.Size([8, 5])
```

`bidirectional=True` legge la sequenza nei due versi. Va benissimo per classificare una registrazione finita, è **vietato** per prevedere il futuro o lavorare in tempo reale: userebbe dati che ancora non esistono.

Per le immagini quasi nessuno parte da zero: si prende una rete già allenata, come una ConvNeXt o una ResNet, e se ne sostituisce l'ultimo layer.

### Che cosa scegliere oggi

| Situazione | Prova per primo | Perché |
|---|---|---|
| Immagini, pochi dati | CNN già allenata | L'ipotesi giusta è dentro l'architettura |
| Immagini, tantissimi dati | Vision transformer o CNN moderna | Si equivalgono: decidono velocità e strumenti |
| Testo | Transformer | Modelli enormi già pronti |
| Sensori, audio, segnali brevi | CNN 1D | Piccola, veloce, parallela |
| Un valore alla volta, su un microcontrollore | GRU | Uno stato piccolo, nessuna finestra da conservare |
| Tabelle | Gradient boosting | Le colonne non hanno vicini |
| Serie temporali di vendite | Baseline stagionale, poi boosting | Spesso basta, ed è più facile da spiegare |

### L'idea che è tornata

Le reti ricorrenti hanno un vantaggio che i transformer non hanno: per ogni parola nuova fanno sempre lo stesso lavoro, mentre l'attention deve riguardare tutto il passato. Negli ultimi anni sono tornate modelli con uno stato, come Mamba, che si possono addestrare in parallelo. Alcuni modelli di linguaggio alternano oggi layer di questo tipo e layer di attention. I gate sono ovunque: nelle reti feed-forward dei transformer, nella Mixture of Experts, in alcune forme di attention.

### Allenare una rete ricorrente

- **Taglia il gradiente** (`clip_grad_norm_`): oltre a svanire può esplodere, e basta un batch.
- **Sequenze di lunghezza diversa**: riempi le più corte e di' alla rete dove finiscono (`pack_padded_sequence`), altrimenti l'ultimo stato riassume il riempimento.
- **Sequenze lunghissime**: spezzale, passa lo stato da un pezzo all'altro, ma stacca il gradiente con `detach()`.
- **Normalizza** ogni sensore con media e deviazione calcolate sul training.

## Errori tipici

- **Sbirciare nel futuro.** Una convoluzione con `padding="same"` centra la finestra e guarda anche avanti. In una previsione è un errore invisibile: risultati splendidi in prova, inutili dal vivo.
- **Confondere le dimensioni.** `Conv1d` vuole (esempi, canali, tempo), `GRU` con `batch_first` vuole (esempi, tempo, canali). Se le scambi, spesso il codice gira lo stesso.
- **Un receptive field troppo piccolo.** La rete non può vedere lo schema, ma la loss scende un po' lo stesso, e sembra solo un modello mediocre.
- **Mescolare i pezzi della stessa registrazione** tra training e test. Finestre vicine sono quasi copie. Si divide per paziente, per macchina, per giorno.
- **Credere che una CNN regga tutto.** Resiste agli spostamenti, non alle rotazioni né ai cambi di scala. Per quelli servono esempi, anche creati con la data augmentation.
- **Usare lo stato dell'utente precedente.** In produzione lo stato va azzerato tra una sequenza e l'altra, altrimenti le previsioni di una persona dipendono da un'altra.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Kernel | Un gruppetto di pesi che scorre su tutto l'ingresso |
| Canale | La mappa prodotta da un kernel |
| Condivisione dei pesi | Gli stessi numeri usati in ogni posizione |
| Receptive field | La parte dell'ingresso che influenza un'uscita |
| Pooling | Riassumere un gruppo di valori in uno solo |
| Inductive bias | Un'ipotesi sui dati messa nell'architettura |
| Stato (*hidden state*) | L'appunto che una rete ricorrente porta con sé |
| Vanishing gradient | Il segnale che si riduce passo dopo passo fino a sparire |
| Gate | Un numero tra 0 e 1 che decide quanto far passare |
| GRU, LSTM | Reti ricorrenti con gate |
| Convoluzione causale | Guarda solo il presente e il passato |
| Dilatazione | Lasciare spazi nel kernel per vedere più lontano |

## Esercizio: Convoluzioni causali e gate, a mano

Scrivi con NumPy i mattoni delle reti che leggono sequenze.

- **`conv1d`** fa scorrere un kernel su un segnale a più canali, con salti (`stride`) e spazi (`dilation`). *Suggerimento: per ogni posizione prendi le colonne `i, i + d, i + 2d...`, moltiplica e somma su tutto.*
- **`causal`** aggiunge gli zeri giusti davanti, così l'uscita ha la stessa lunghezza dell'ingresso e non guarda mai avanti. *Suggerimento: servono `(k - 1) * dilation` zeri, solo a sinistra.*
- **`receptive_field`** calcola quanti istanti vede una pila di layer.
- **`params`** conta i parametri di un layer convoluzionale e di uno denso che producono la stessa uscita.
- **`gru_step`** calcola un passo di GRU con i gate. *Suggerimento: segui le formule nella descrizione, nell'ordine.*
- **`half_life`** dice dopo quanti passi resta metà del ricordo, se il gate riscrive sempre la quota `z`.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 29
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Insegnare gli spostamenti.** Allena la rete densa su cifre spostate a caso di 0-3 pixel. Quanto migliora? Quanti esempi servono per raggiungere la convoluzionale? *Suggerimento: applica `torch.roll` con uno spostamento diverso a ogni batch.*
2. **Più lontano.** Nel passo 6 arriva a 100 simboli con la GRU. *Suggerimento: abbassa ancora il valore iniziale dei gate, poi prova una sequenza più corta all'inizio e allungala man mano.*
3. **Sedici o centosessantotto?** Nel passo 7 la rete vede 16 ore. Portala a vedere una settimana intera e guarda se si avvicina a 0,120. *Suggerimento: con kernel da 2 servono 8 layer, che vedono 256 ore. Allunga anche `unfold`.*
4. **Un segnale vero.** Scarica un dataset di accelerometri, come "Human Activity Recognition" di UCI, e riconosci se una persona cammina, sale le scale o sta seduta. *Suggerimento: dividi per persona, non per finestra.*

**Hai finito quando** hai una CNN 1D e una GRU sullo stesso segnale vero, con un test diviso per persona o macchina, sai dire quanto passato vede ognuna, le confronti con una regola banale, e sai spiegare quale metteresti su un dispositivo a batteria.

## Mettiti alla prova

**1. Una rete densa riconosce il 92% delle cifre al centro del foglio e il 2% di quelle spostate di due pixel. Perché?**

- **A.** Ha pochi parametri
- **B.** Ha un peso diverso per ogni pixel, quindi ha imparato le cifre solo in quel punto
- **C.** Le cifre spostate sono più difficili anche per noi

<details>
<summary>Risposta</summary>

**B.** Per lei il pixel 40 e il pixel 41 sono due colonne qualsiasi di una tabella. Spostando la cifra cambia tutto l'ingresso.

</details>

**2. Che cosa vuol dire che una convoluzione condivide i pesi?**

- **A.** Usa gli stessi numeri in ogni posizione
- **B.** Usa i pesi di un'altra rete
- **C.** Divide i pesi tra più computer

<details>
<summary>Risposta</summary>

**A.** Un kernel che trova un bordo a sinistra lo trova anche a destra. Servono meno parametri e meno esempi.

</details>

**3. In una rete ricorrente semplice, che cosa succede al ricordo della prima parola?**

- **A.** Resta intatto
- **B.** Cresce a ogni passo
- **C.** Si riduce di una certa quota a ogni passo, quindi svanisce in fretta

<details>
<summary>Risposta</summary>

**C.** Moltiplicare ottanta volte per un numero minore di 1 porta quasi a zero. È il vanishing gradient, visto lungo il tempo.

</details>

**4. A che cosa serve un gate?**

- **A.** A decidere quanto riscrivere dell'appunto e quanto lasciare com'è
- **B.** A bloccare gli utenti non autorizzati
- **C.** A rendere la rete più veloce

<details>
<summary>Risposta</summary>

**A.** Se il gate resta quasi chiuso, lo stato passa avanti quasi identico e il ricordo dura.

</details>

**5. Un sensore a batteria misura le vibrazioni di un motore. Quale modello provi per primo?**

- **A.** Un transformer da un miliardo di parametri
- **B.** Una rete densa su ogni singolo valore
- **C.** Una piccola rete convoluzionale nel tempo

<details>
<summary>Risposta</summary>

**C.** Lo schema della vibrazione può comparire in qualsiasi istante, i dati sono pochi e il dispositivo è minuscolo.

</details>

## Per approfondire

- [Dive into Deep Learning: convolutional networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html)
- [Understanding LSTM networks (Christopher Olah)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [An empirical evaluation of convolutional and recurrent networks for sequences](https://arxiv.org/abs/1803.01271)

---

[← 28. La rete non impara: come trovare il problema](../28-training-debugging/README.it.md) &nbsp;·&nbsp; [30. Embedding: rappresentare il significato con i vettori →](../30-embeddings/README.it.md)
