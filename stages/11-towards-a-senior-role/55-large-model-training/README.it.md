[ML Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Addestrare un modello grande: budget, dati, guasti

Un training da settimane si può provare una volta sola. Impari a prevederne il risultato con run piccoli, a ripulire i dati dai doppioni, a salvare al momento giusto e a ripartire esattamente da dove eri.

[English](README.md) · Italiano &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/55-large-model-training/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/large-model-training)

## A cosa serve

Il tuo team vuole un modello specializzato nei documenti legali. Il preventivo dice: 256 GPU per cinque giorni, più di 80.000 euro. Domani si parte.

Le domande che ti farà chi paga sono tre.

1. **Quanto sarà bravo?** Con un modello piccolo provi, guardi, riprovi. Qui non puoi: il secondo tentativo costa altri 80.000 euro.
2. **Con quali dati?** Se una pagina su tre è una copia, un terzo dei soldi serve a rileggere.
3. **E se si rompe?** Durante l'addestramento di Llama 3, su oltre 16.000 GPU, Meta ha contato 419 interruzioni impreviste in 54 giorni. Una ogni tre ore.

La lezione sul training distribuito spiegava come *dividere* il lavoro tra le schede. Questa spiega come **pianificarlo e portarlo in fondo**. Sono competenze che servono anche in piccolo: chi lancia un fine-tuning di due giorni e lo perde alla quarantesima ora ha lo stesso problema.

Un avvertimento onesto: qui non addestrerai un modello grande. Costruirai ogni pezzo in miniatura, sul tuo computer, dove puoi vedere se funziona.

## Come funziona

### Il conto delle operazioni

Per ogni token, ogni parametro fa una moltiplicazione e una somma all'andata: due operazioni. Al ritorno, per calcolare i gradienti, il lavoro è circa il doppio. In tutto

$$\text{operazioni} \approx 6 \cdot N \cdot D$$

dove $N$ sono i parametri e $D$ i token di training. Dividi per quante operazioni al secondo fa **davvero** una scheda, che è spesso il 30-50% di quelle scritte sulla confezione, e ottieni le ore. (Nei modelli Mixture of Experts contano solo i parametri usati per ogni token.)

### La loss segue una legge

Se fai crescere insieme modello, dati e calcolo, la loss scende in modo sorprendentemente regolare:

$$L(C) \approx a \cdot C^{-b}$$

Letta a parole: ogni volta che il calcolo $C$ si moltiplica per dieci, la loss si moltiplica per lo stesso numero, un po' minore di 1. In un grafico con le scale logaritmiche è una **retta**, e una retta si può prolungare. È la **scaling law**.

![Prevedere il run grande](figures/ladder.it.svg)

*Cinque addestramenti veri, che farai al passo 2. La retta usa tre run piccoli e indovina il quinto.*

### Un modello più grande o più dati?

Con lo stesso budget puoi scegliere: molti parametri e pochi token, o il contrario. Lo studio *Chinchilla* del 2022 ha proposto questa forma:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

$E$ è il pavimento: l'incertezza del linguaggio, che nessun modello toglie. Il secondo termine è il prezzo di un modello piccolo, il terzo quello di pochi dati.

![Lo stesso budget speso in modi diversi](figures/balance.it.svg)

*Il fondo della valle è largo: sbagliare del doppio costa poco. Sbagliare di dieci volte costa molto.*

Attenzione: è il miglior punto per chi paga solo il **training**. Se il modello verrà usato da milioni di persone, conviene farlo più piccolo e addestrarlo molto più a lungo, perché poi ogni risposta costa meno. Per questo i modelli di oggi vedono spesso centinaia o migliaia di token per parametro.

### I dati passano da quattro filtri

![I filtri dei dati](figures/funnel.it.svg)

*Lingua e qualità, copie, test. In ogni progetto le proporzioni sono diverse: misurale.*

Le copie identiche si trovano confrontando un'impronta del testo. Quelle **quasi** identiche, come la stessa notizia ripresa da cento siti, sono più difficili. Si spezza ogni pagina in gruppi di cinque parole e si misura quanti ne hanno in comune:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

cioè gruppi in comune diviso gruppi totali. Ma con un miliardo di pagine non puoi confrontare tutte le coppie. Serve una scorciatoia, il **MinHash**, che costruirai al passo 4.

### Salvare senza sprecare

Un **checkpoint** è una fotografia completa del training. Quando qualcosa si rompe si riparte dall'ultima, e il lavoro fatto dopo va perso.

![Guasto e ripartenza](figures/timeline.it.svg)

Se salvare richiede un tempo $C$ e i guasti arrivano in media ogni $M$, l'intervallo migliore è circa

$$T = \sqrt{2 \, C \, M}$$

È la formula di Young e Daly, nata negli anni Settanta per altri calcolatori. Vale quando $C$ è molto più piccolo di $M$.

## Scriviamo il codice

### Passo 1: il preventivo

Prezzo, velocità della scheda e percentuale usata sono ipotesi nostre: cambiale con le tue. Non contano prove, errori, dischi e persone.

```python
def bill(params, tokens, cards, card_ops=1e15, used=0.4, price=2.5):
    """6 operations per parameter per token: 2 to go forward, 4 to come back"""
    ops = 6 * params * tokens
    hours = ops / (card_ops * used) / 3600
    return ops, hours, hours * price, hours / cards / 24

for name, params, tokens, cards in (("small", 1e9, 5e10, 8), ("medium", 8e9, 1e12, 256),
                                    ("large", 7e10, 1.5e13, 8192)):
    ops, hours, euro, days = bill(params, tokens, cards)
    print(f"{name:6} {ops:.0e} operations, {hours:11,.0f} card-hours, "
          f"{euro:12,.0f} euros, {days:5.1f} days on {cards} cards")
```
```text
small  3e+20 operations,         208 card-hours,          521 euros,   1.1 days on 8 cards
medium 5e+22 operations,      33,333 card-hours,       83,333 euros,   5.4 days on 256 cards
large  6e+24 operations,   4,375,000 card-hours,   10,937,500 euros,  22.3 days on 8192 cards
```

Da "piccolo" a "grande" il costo passa da 500 euro a 11 milioni. Il modello a 70 miliardi di parametri si addestra in tre settimane solo se si trovano 8.192 schede che non si fermano mai.

### Passo 2: la scala

Addestriamo cinque reti sempre più grandi a indovinare il carattere successivo. Il testo è il codice della libreria standard di Python, che hai già sul disco. Ogni gradino usa circa quattro volte il calcolo del precedente.

```python
import pathlib, sysconfig, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

folder = pathlib.Path(sysconfig.get_paths()["stdlib"])            # free text everybody has
text = b"".join(p.read_bytes() for p in sorted(folder.glob("*.py")))[:4_000_000]
data = torch.tensor(np.frombuffer(text, np.uint8).copy()).long()
train, val = data[:3_600_000], data[3_600_000:]

def batch(source, size, rng, context=16):
    i = torch.randint(0, len(source) - context - 1, (size,), generator=rng)
    return source[i[:, None] + torch.arange(context)], source[i + context]

class Tiny(nn.Module):
    def __init__(self, width):
        super().__init__(); self.look = nn.Embedding(256, 16)
        self.body = nn.Sequential(nn.Linear(256, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU())
        self.out = nn.Linear(width, 256)
    def forward(self, x): return self.out(self.body(self.look(x).flatten(1)))

def run(width, steps):
    torch.manual_seed(0); rng = torch.Generator().manual_seed(0)
    net = Tiny(width); opt = torch.optim.AdamW(net.parameters(), 3e-3)
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = 3e-3 * min(1, (s + 1) / 50) * (1 - s / steps)
        x, y = batch(train, 256, rng); loss = F.cross_entropy(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    x, y = batch(val, 20_000, torch.Generator().manual_seed(1))
    with torch.no_grad(): return F.cross_entropy(net(x), y).item()

widths = [16, 32, 64, 128, 256]; steps = [150, 300, 600, 1200, 2400]     # each about 4 times bigger
work = []; losses = []
for w, k in zip(widths, steps):
    size = sum(p.numel() for p in Tiny(w).parameters())
    work.append(6 * size * 256 * k); losses.append(run(w, k))
    print(f"width {w:3}, {k:4} steps: {work[-1]:.1e} operations, loss {losses[-1]:.3f}")
```
```text
width  16,  150 steps: 3.0e+09 operations, loss 2.974
width  32,  300 steps: 1.0e+10 operations, loss 2.645
width  64,  600 steps: 3.8e+10 operations, loss 2.270
width 128, 1200 steps: 1.6e+11 operations, loss 1.938
width 256, 2400 steps: 7.4e+11 operations, loss 1.643
```

Ora la previsione. Usiamo i run due, tre e quattro per tracciare la retta, e **non guardiamo** il quinto.

```python
slope, start = np.polyfit(np.log(work[1:4]), np.log(losses[1:4]), 1)        # a line, in logarithms
guess = np.exp(start + slope * np.log(work[4]))
print(f"every time the work grows 10 times the loss is multiplied by {10**slope:.2f}")
print(f"predicted for the largest: {guess:.3f}, measured: {losses[4]:.3f}")
```
```text
every time the work grows 10 times the loss is multiplied by 0.77
predicted for the largest: 1.628, measured: 1.643
```

Previsto 1,628, misurato 1,643. È questo che si fa prima di spendere: una scala di prove che costano l'1%, il 5%, il 20%. Se il gradino successivo non cade dove dovrebbe, c'è un errore da trovare **adesso**.

Due cautele. Il primo run era fuori dalla retta: i modelli troppo piccoli non fanno testo. E una retta non può scendere per sempre, perché prima o poi si sente il pavimento $E$.

### Passo 3: dividere il budget

Quanti parametri, dato il budget? Usiamo la formula di Chinchilla con due gruppi di numeri: quelli pubblicati nel 2022 e quelli ricavati nel 2024 da altri ricercatori, a partire dagli stessi esperimenti.

```python
def curve(n, d, k):
    """Loss for n parameters and d tokens: a floor + the price of a small model + of little data"""
    e, a, alpha, b, beta = k; return e + a / n**alpha + b / d**beta

first = (1.69, 406.4, 0.34, 410.7, 0.28)                         # published with Chinchilla, 2022
again = (1.8172, 482.01, 0.3478, 2085.43, 0.3658)                # same points, fitted again in 2024
for budget in (1e21, 1e23, 1e25):
    row = []
    for k in (first, again):
        n = np.logspace(7, 13, 6001); d = budget / (6 * n); i = curve(n, d, k).argmin()
        row.append(f"{n[i]:.1e} parameters, {d[i] / n[i]:5.0f} tokens each")
    print(f"{budget:.0e}:", " | ".join(row))
```
```text
1e+21: 1.8e+09 parameters,    50 tokens each | 2.8e+09 parameters,    22 tokens each
1e+23: 1.5e+10 parameters,    78 tokens each | 2.9e+10 parameters,    19 tokens each
1e+25: 1.2e+11 parameters,   122 tokens each | 3.1e+11 parameters,    17 tokens each
```

Con gli stessi dati, a budget grande, un gruppo di numeri dice 122 token per parametro e l'altro 17. I secondi concordano con la regola che tutti citano: **circa 20 token per parametro**. Il motivo è istruttivo: secondo la rilettura del 2024, i numeri pubblicati non descrivevano bene i punti.

La lezione pratica: non copiare le costanti di altri per decidere una spesa. Dati, tokenizer e architettura diversi danno curve diverse. Copia il **metodo**, e misura le tue.

### Passo 4: trovare le copie

MinHash funziona così. Mescola tutti i gruppi di parole possibili e, per ogni pagina, tieni quello che viene per primo. La probabilità che due pagine tengano **lo stesso** è proprio la loro somiglianza $J$. Ripetendo con 64 mescolamenti, la frazione di risultati uguali è una stima. Così ogni pagina, lunga o corta, diventa 64 numeri.

```python
import hashlib, re

def pieces(doc, k=5):
    w = re.findall(r"\w+", doc.lower())
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}

def signature(doc, n=64):
    """For each of n shuffles of all possible pieces, keep the one that comes first"""
    h = np.array([int.from_bytes(hashlib.blake2b(p.encode(), digest_size=4).digest(), "big")
                  for p in pieces(doc)], np.uint64)
    r = np.random.default_rng(0); a, b = r.integers(1, 2**31, (2, n, 1)).astype(np.uint64)
    return ((a * h + b) % np.uint64(2**31 - 1)).min(1)

page = ("The museum opens at nine and closes at six every day except Monday. Tickets cost twelve "
        "euros and children under ten enter free. The garden behind the building stays open later.")
same = page.replace("twelve", "fourteen"); other = page[::-1]
A, B, C = (signature(d) for d in (page, same, other))
true = len(pieces(page) & pieces(same)) / len(pieces(page) | pieces(same))
print(f"price changed: estimated {np.mean(A == B):.0%}, true {true:.0%}")
print(f"another page: {np.mean(A == C):.0%}")

def twins(signatures, bands=16):
    """Two pages meet only if a whole band of four numbers is identical"""
    seen, out = {}, set()
    for i, s in enumerate(signatures):
        for j, band in enumerate(s.reshape(bands, -1)):
            k = (j, band.tobytes())
            if k in seen: out.add((seen[k], i))
            else: seen[k] = i
    return out

print("pairs to look at:", twins([A, C, B]))
found = lambda s: 1 - (1 - s**4) ** 16
print("chance to be found:", {f"{s:.0%}": f"{found(s):.0%}" for s in (0.2, 0.4, 0.6, 0.8)})
```
```text
price changed: estimated 61%, true 69%
another page: 0%
pairs to look at: {(0, 2)}
chance to be found: {'20%': '3%', '40%': '34%', '60%': '89%', '80%': '100%'}
```

Una sola parola cambiata, `twelve` in `fourteen`, e la somiglianza vera scende già al 69%: ogni parola sta in cinque gruppi. La stima dice 61%.

`twins` evita di confrontare tutto con tutto. Divide i 64 numeri in 16 bande da 4 e mette nello stesso cassetto le pagine con una banda identica. Solo quelle si confrontano davvero.

![La probabilità di incontrarsi](figures/scurve.it.svg)

*Cambiando il numero di bande si sposta la soglia. Qui è attorno al 50%.*

Lo stesso strumento serve per il quarto filtro: cercare nel training le domande dei benchmark con cui misurerai il modello.

### Passo 5: ripartire davvero da lì

Fermiamo l'addestramento al passo 400 e facciamone altri tre, in quattro modi: senza fermarsi, con tutto lo stato, senza la posizione nei dati, senza l'ottimizzatore.

```python
probe = batch(val, 20_000, torch.Generator().manual_seed(1))

def check(net):
    with torch.no_grad(): return F.cross_entropy(net(probe[0]), probe[1]).item()

def train_from(state, stop, keep=("net", "opt", "rng")):
    """Continues from a saved state. What is not in `keep` starts again from zero"""
    torch.manual_seed(0); net = Tiny(32); opt = torch.optim.AdamW(net.parameters(), 3e-3)
    rng = torch.Generator().manual_seed(0); step = 0
    if state:
        step = state["step"]
        if "net" in keep: net.load_state_dict(state["net"])
        if "opt" in keep: opt.load_state_dict(state["opt"])
        if "rng" in keep: rng.set_state(state["rng"])
    for step in range(step, stop):
        x, y = batch(train, 256, rng); loss = F.cross_entropy(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return {"net": net.state_dict(), "opt": opt.state_dict(), "rng": rng.get_state(),
            "step": stop, "loss": check(net)}

import copy
whole = train_from(None, 403)["loss"]; saved = copy.deepcopy(train_from(None, 400))
print(f"never stopped          {whole:.6f}")
for keep in (("net", "opt", "rng"), ("net", "opt"), ("net", "rng")):
    print(f"resumed with {'+'.join(keep):12}{train_from(saved, 403, keep)['loss']:.6f}")
```
```text
never stopped          2.322783
resumed with net+opt+rng 2.322783
resumed with net+opt     2.311166
resumed with net+rng     2.342753
```

Con lo stato completo il risultato è **identico fino all'ultima cifra**. È la prova da fare su ogni sistema di checkpoint: se i numeri coincidono, non manca nulla.

Senza l'ottimizzatore la loss peggiora subito. Senza la posizione nei dati qui è perfino un po' più bassa, per caso, ed è questo che la rende pericolosa: nessun grafico ti avverte che il modello sta rileggendo le prime pagine e non vedrà mai le ultime.

### Passo 6: ogni quanto salvare

Simuliamo 40 giorni di lavoro con un guasto ogni 3,1 ore in media, come nel caso di Llama 3. Supponiamo 2 minuti per salvare e 15 per ripartire.

```python
def simulate(every, save, mtbf, restart, need, seed=0):
    """Hours. Time to finish `need` hours of work, if something breaks every `mtbf` on average"""
    rng = np.random.default_rng(seed); clock = done = 0.0; crash = rng.exponential(mtbf)
    while done < need:
        block = min(every, need - done); end = clock + block + save
        if end <= crash: clock, done = end, done + block              # saved: this is safe
        else: clock = crash + restart; crash = clock + rng.exponential(mtbf)      # block lost
    return clock

save, mtbf, restart, need = 2 / 60, 3.1, 0.25, 24 * 40
best = np.sqrt(2 * save * mtbf)
print(f"suggested: every {best * 60:.0f} minutes")
for minutes in (5, 15, 27, 60, 180):
    hours = np.mean([simulate(minutes / 60, save, mtbf, restart, need, s) for s in range(20)])
    print(f"every {minutes:3} minutes: {need / hours:.0%} of time useful, {hours / 24:.0f} days")
```
```text
suggested: every 27 minutes
every   5 minutes: 65% of time useful, 62 days
every  15 minutes: 78% of time useful, 51 days
every  27 minutes: 80% of time useful, 50 days
every  60 minutes: 76% of time useful, 53 days
every 180 minutes: 53% of time useful, 75 days
```

![La valle degli intervalli](figures/valley.it.svg)

*La formula, che si scrive in una riga, trova il massimo della simulazione.*

Anche facendo tutto bene, un quinto del tempo va perso. Per migliorare non basta cambiare intervallo: bisogna abbassare i due costi. Se il salvataggio avviene in background, $C$ scende a pochi secondi. Se la macchina rotta viene sostituita da sola, la ripartenza dura due minuti. Meta dichiara di aver superato il 90% di tempo utile.

### Passo 7: un guardiano per i batch rotti

Un file corrotto entra nel training per 30 passi. Un guardiano confronta la grandezza del gradiente con quella abituale: se è più di quattro volte tanto, salta il passo.

```python
def guarded(net, opt, batches, limit=4.0):
    """Skips the steps whose gradient is far larger than usual. Returns losses and skipped steps"""
    usual, losses, skipped = None, [], []
    for i, (x, y) in enumerate(batches):
        loss = F.cross_entropy(net(x), y); opt.zero_grad(); loss.backward()
        size = nn.utils.clip_grad_norm_(net.parameters(), 1e9).item(); losses.append(loss.item())
        if not np.isfinite(size) or (i > 20 and size > limit * usual): skipped.append(i); continue
        usual = size if usual is None else 0.95 * usual + 0.05 * size; opt.step()
    return losses, skipped

def feed(bad=range(200, 230)):
    rng = torch.Generator().manual_seed(3)
    for i in range(400):
        x, y = batch(train, 256, rng)
        yield (torch.zeros_like(x), torch.full_like(y, 255)) if i in bad else (x, y)  # broken file

for name, limit in (("no guard", 1e9), ("guard", 4.0)):
    torch.manual_seed(0); net = Tiny(64); opt = torch.optim.AdamW(net.parameters(), 1e-2)
    got, skipped = guarded(net, opt, feed(), limit)
    print(f"{name:8} before {np.mean(got[180:200]):.2f}, just after {np.mean(got[230:235]):.2f}, "
          f"at the end {np.mean(got[-20:]):.2f}, steps skipped {len(skipped)}")
```
```text
no guard before 2.30, just after 2.80, at the end 2.12, steps skipped 0
guard    before 2.30, just after 2.36, at the end 2.10, steps skipped 30
```

Senza guardiano la loss sale da 2,30 a 2,80. Poi si riprende, ma i passi per tornare indietro si pagano. Col guardiano quasi non si nota.

Il guardiano però **deve far rumore**. Se salta un passo su diecimila è un file rotto. Se ne salta uno su dieci, hai un problema vero e lui lo sta nascondendo.

Per eseguirlo: `python learn.py run 55`.

## In produzione

### Il checkpoint con PyTorch

Con un modello diviso tra molte schede, ognuna salva il suo pezzo. `async_save` copia lo stato in memoria e scrive su disco mentre il training continua.

```python
import pathlib, torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

folder = pathlib.Path("checkpoints")

def snapshot(model, optimizer, loader, step):
    weights, optim = get_state_dict(model, optimizer)          # works with FSDP pieces too
    return {"model": weights, "optim": optim, "step": step,
            "data": loader.state_dict(), "rng": torch.get_rng_state()}

def save(state, step, pending=None):
    if pending: pending.result()                               # the previous save must be finished
    return dcp.async_save(state, checkpoint_id=folder / f"step-{step:08}")

def resume(model, optimizer, loader):
    done = sorted(p.parent for p in folder.glob("step-*/.metadata"))    # written last: it is complete
    if not done: return 0
    state = snapshot(model, optimizer, loader, 0)
    dcp.load(state, checkpoint_id=done[-1])
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
    loader.load_state_dict(state["data"]); torch.set_rng_state(state["rng"])
    return state["step"]
```

Il file `.metadata` è scritto per ultimo: se manca, quel checkpoint è a metà e va ignorato. Il `loader` deve saper dire a che punto è. Con molte GPU il numero casuale va salvato per ognuna.

Il programma si lancia in modo che riparta da solo:

```bash
torchrun --nnodes=32 --nproc-per-node=8 --max-restarts=20 \
  --rdzv-backend=c10d --rdzv-endpoint=$HEAD:29500 train.py
```

### Prima di spendere

| Controllo | Quando va bene |
|---|---|
| Overfitting su un solo batch | La loss va quasi a zero |
| Ripartenza | Loss identica con e senza interruzione |
| Scala dei run | L'ultimo gradino cade entro il 2% dalla previsione |
| Prova di un'ora con tutte le schede | La velocità è quella del preventivo |
| Guasto provocato | Uccidi un processo: riparte senza che nessuno intervenga |
| Copie e test | Nessuna domanda dei benchmark nel training |

Il guasto provocato è quello che tutti saltano. Un sistema di ripristino mai provato non è un sistema di ripristino.

### Trovare il learning rate

Un learning rate buono per il modello piccolo può essere troppo alto per quello grande. Ci sono due strade: cercarlo a ogni gradino della scala e prolungare anche quella tendenza, oppure usare una parametrizzazione, chiamata **muP**, pensata proprio perché il valore migliore resti lo stesso quando la rete si allarga.

### Durante il run

Guarda poche curve, sempre le stesse: loss di training e su dati separati, grandezza del gradiente, token al secondo, ore dall'ultimo checkpoint, passi saltati. Tieni un **diario**: ogni riavvio e ogni modifica, con data e motivo. Dopo un mese nessuno ricorda perché il learning rate è cambiato al passo 41.000.

Decidi prima **chi può fermare tutto** e con quale criterio, per esempio: loss sopra la previsione del 5% per 2.000 passi. Alle tre di notte non si discute.

### E se non serve?

Addestrare da zero è quasi sempre la scelta sbagliata. Prima vengono un prompt migliore, il RAG, il fine-tuning, e poi il *continued pretraining*, cioè far leggere i tuoi documenti a un modello aperto già addestrato. Ha senso partire da zero se i dati sono di un altro tipo, come proteine, segnali o una lingua assente, oppure per ragioni legali.

## Errori tipici

- **Prolungare la retta troppo in là.** Tre punti vicini non dicono niente su un run mille volte più grande. Avanza di 4-10 volte alla volta.
- **Confondere la loss con l'utilità.** La loss si prevede bene. La capacità di fare un certo compito molto meno: misurala a ogni gradino.
- **Filtrare troppo.** Un filtro di qualità addestrato su Wikipedia butta via dialetti, forum, codice. Leggi cento pagine scartate a caso.
- **Checkpoint che riempiono il disco.** Un modello da 70 miliardi con l'ottimizzatore pesa vicino a un terabyte. Tieni gli ultimi tre e uno ogni tanto.
- **Un checkpoint mai riletto.** File scritti e corrotti, scoperti il giorno del guasto. Ricaricane uno ogni giorno.
- **Una scheda lenta.** Tutte aspettano la più lenta. Registra il tempo per ogni macchina, non solo la media.
- **Errori silenziosi.** Una GPU difettosa può sbagliare i calcoli senza fermarsi. Se la loss si muove in modo strano, ripeti lo stesso passo su un'altra macchina.
- **Cambiare tre cose insieme** a metà run. Se migliora, non sai perché. Se peggiora, nemmeno.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| FLOP | Un'operazione tra numeri con la virgola |
| Scaling law | La regola con cui la loss scende al crescere delle risorse |
| Compute-optimal | La divisione migliore tra parametri e dati per un budget di training |
| Pretraining | Il primo addestramento, su enormi quantità di testo |
| Deduplica | Togliere le pagine uguali o quasi |
| MinHash | Un'impronta corta che permette di stimare quanto due testi si somigliano |
| Contaminazione | Domande del test finite nel training |
| Checkpoint | Una fotografia completa da cui ripartire |
| MTBF | Il tempo medio tra due guasti |
| Goodput | La parte del tempo che produce lavoro utile |
| muP | Una parametrizzazione che mantiene valido il learning rate cambiando larghezza |

## Esercizio: Preventivo, copie e checkpoint

Scrivi gli strumenti che servono prima e durante un training costoso.

- **`quote`** stima ore di scheda e giorni. *Suggerimento: 6 operazioni per parametro e per token; dividi per la velocità realmente usata.*
- **`predict`** traccia la retta nei logaritmi e la prolunga. *Suggerimento: `np.polyfit` su logaritmi, poi `np.exp`.*
- **`jaccard`** misura la somiglianza tra due testi a gruppi di parole.
- **`drop_copies`** tiene solo le pagine che non somigliano a nessuna già tenuta. *Suggerimento: scorri in ordine e confronta con quelle tenute.*
- **`best_interval`** applica la formula di Young e Daly e sceglie un numero intero di passi, almeno 1.
- **`last_complete`** trova il checkpoint da cui ripartire, ignorando quelli scritti a metà.
- **`Resumable`** è un caricatore di dati che mescola gli esempi e riparte dal punto esatto. *Suggerimento: l'ordine deve dipendere solo da seme ed epoca, così basta salvare due numeri.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 55
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Un gradino in più.** Aggiungi un run quattro volte più grande al passo 2. Prima scrivi la previsione, poi lancialo. *Suggerimento: larghezza 512, 4.800 passi. Rifai la retta con gli ultimi tre punti.*
2. **Le tue copie.** Applica `signature` e `twins` ai file di una cartella vera. *Suggerimento: per i file di testo corti riduci `k` a 3 e controlla a mano dieci coppie trovate.*
3. **Salvare in background.** Nel passo 6 porta il salvataggio a 5 secondi e la ripartenza a 2 minuti. Che intervallo suggerisce la formula? Quanto tempo utile ottieni? *Suggerimento: attento alle unità, la funzione vuole ore.*
4. **Il guasto vero.** Prendi un tuo training, uccidilo a metà con `kill -9` e fallo ripartire. *Suggerimento: confronta la loss al passo finale con quella di un run mai interrotto e uguale in tutto il resto.*

**Hai finito quando** hai un preventivo con le ipotesi scritte, una previsione confermata da un run più grande, una ripartenza identica fino all'ultima cifra, un intervallo di salvataggio motivato, e una regola scritta per fermare tutto.

## Mettiti alla prova

**1. Devi addestrare un modello da 80.000 euro. Che cosa fai prima?**

- **A.** Lo lanci e guardi la loss
- **B.** Lanci run sempre più grandi e controlli che ognuno prevedesse il successivo
- **C.** Compri più GPU

<details>
<summary>Risposta</summary>

**B.** Se la loss segue una retta in scala logaritmica, il run grande ha un risultato atteso. Se non ci cade, c'è un errore.

</details>

**2. Che cosa dice la formula 6 × parametri × token?**

- **A.** La memoria necessaria
- **B.** Circa quante operazioni servono per l'addestramento
- **C.** La loss finale

<details>
<summary>Risposta</summary>

**B.** Due operazioni per parametro e per token all'andata, quattro al ritorno. Diviso per la velocità vera delle schede dà le ore.

</details>

**3. Riparti da un checkpoint che contiene solo i pesi. Che cosa hai perso?**

- **A.** Niente: i pesi sono il modello
- **B.** Lo stato dell'ottimizzatore e la posizione nei dati
- **C.** Solo la configurazione

<details>
<summary>Risposta</summary>

**B.** Adam riparte senza memoria e i dati ricominciano dall'inizio: alcuni esempi si vedono due volte, altri mai.

</details>

**4. Salvare richiede 2 minuti e c'è un guasto ogni 3 ore. Ogni quanto salvi?**

- **A.** Ogni 5 minuti, per sicurezza
- **B.** Ogni 3 ore, quanto dura in media
- **C.** Ogni mezz'ora circa

<details>
<summary>Risposta</summary>

**C.** La radice di 2 × 2 × 185 minuti fa 27. Più spesso si spreca tempo a salvare, più di rado a rifare il lavoro perso.

</details>

**5. Perché togliere le pagine quasi uguali dal training?**

- **A.** Per occupare meno disco
- **B.** Il modello ne impara il testo a memoria e paghi per rileggere la stessa cosa
- **C.** Perché rallentano il tokenizer

<details>
<summary>Risposta</summary>

**B.** E se un doppione finisce nel test, misuri la memoria, non la bravura.

</details>

## Per approfondire

- [Training compute-optimal large language models (Chinchilla)](https://arxiv.org/abs/2203.15556)
- [Chinchilla scaling: a replication attempt](https://arxiv.org/abs/2404.10102)
- [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783)
- [PyTorch: asynchronous saving with distributed checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

---

[← 54. Training distribuito: quando una GPU non basta](../54-distributed-training/README.it.md) &nbsp;·&nbsp; [56. Profiling: dove finiscono tempo e memoria, su CPU e GPU →](../56-profiling-performance/README.it.md)
