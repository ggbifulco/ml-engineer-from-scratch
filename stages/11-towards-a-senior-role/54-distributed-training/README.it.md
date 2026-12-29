[ML Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Training distribuito: quando una GPU non basta

Il modello non entra in memoria, oppure il training dura un mese. Scopri dove finiscono i gigabyte, come si divide il lavoro tra più GPU e perché con il doppio delle schede non vai al doppio della velocità.

[English](README.md) · Italiano &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/54-distributed-training/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/distributed-training)

## A cosa serve

Lanci il training e dopo tre secondi compare `CUDA out of memory`. Il modello pesa 28 GB, la scheda ne ha 24. Riduci il batch a uno: stesso errore. Oppure il modello entra, ma la stima dice che finirà tra ventisei giorni.

Sono due problemi diversi, e vanno tenuti separati:

- **non c'è spazio**: il modello non entra;
- **non c'è tempo**: il modello entra, ma è lento.

La soluzione a entrambi sembra "più GPU", ma le tecniche non sono le stesse, e sbagliare strada costa caro: una macchina con otto GPU potenti può costare decine di euro l'ora. Prima di noleggiarla conviene capire bene che cosa ci farà.

In questa lezione simulerai tutto sul tuo computer, senza GPU, perché le idee sono fatte di somme e medie. Imparerai:

- dove finisce la memoria durante un training;
- a ottenere un batch grande da una scheda piccola;
- come più GPU restano sincronizzate;
- quanta velocità aspettarti davvero;
- a dividere un modello che non entra da nessuna parte.

## Come funziona

### Dove finiscono i gigabyte

Per **usare** un modello servono i pesi. Per **addestrarlo** serve molto di più. Ogni numero a 32 bit occupa 4 byte, e per ogni parametro si tengono in memoria:

| Che cosa | Byte per parametro |
|---|--:|
| Il peso | 4 |
| Il suo gradiente | 4 |
| Le due medie di Adam | 8 |
| **Totale** | **16** |

Con $N$ parametri:

$$
\text{memoria} \approx 16 \, N \text{ byte}
$$

Un miliardo di byte è un gigabyte, quindi il conto a mente è facile: **16 GB per ogni miliardo di parametri**.

![La memoria per un modello da 7 miliardi](figures/memory.it.svg)

*Con una scheda da 24 GB non entrano nemmeno i pesi. Con una da 80 non entra Adam.*

A questi si aggiungono le **attivazioni**, i risultati intermedi di ogni layer: durante il forward vanno conservati, perché serviranno al backward. Dipendono dalla dimensione del batch e dalla lunghezza dei testi o delle immagini.

### Un batch grande da una scheda piccola

La loss di un batch è una media, e il gradiente di una media è la media dei gradienti. Quindi, dividendo 64 esempi in 4 gruppi da 16:

$$
\nabla L = \frac{1}{4}\left( \nabla L_1 + \nabla L_2 + \nabla L_3 + \nabla L_4 \right)
$$

$\nabla L_k$ è il gradiente calcolato sul gruppo $k$. Si può fare **un gruppo alla volta**, lasciando che i gradienti si sommino, e correggere i pesi solo alla fine. È la **gradient accumulation**.

![Quattro batch piccoli e una sola correzione](figures/accumulate.it.svg)

*Meno memoria per le attivazioni, stesso risultato. Il tempo non diminuisce.*

### Dividere gli esempi: data parallel

La stessa formula funziona se i quattro gruppi li calcolano quattro GPU **insieme**. Ognuna ha una copia completa del modello, lavora sui suoi esempi, poi tutte si scambiano i gradienti e fanno la media.

![Quattro GPU con lo stesso modello](figures/ddp.it.svg)

*Pesi uguali all'inizio, gradienti uguali dopo la media: le copie restano identiche per sempre.*

In PyTorch si chiama **DistributedDataParallel** (DDP). Risolve il problema del **tempo**, non quello dello spazio: ogni GPU deve contenere tutto.

### Mettersi d'accordo senza un capo

Come si calcola la media di miliardi di numeri sparsi su 8 schede? Mandarli tutti a una sola la intaserebbe. L'operazione **all-reduce** si può fare facendo girare i pezzi in un anello: ognuno parla solo con il vicino.

![L'anello e il server centrale](figures/ring.it.svg)

*Nell'anello il lavoro di ognuno quasi non dipende da quanti sono.*

Con $n$ GPU e un gradiente di dimensione $G$, ognuna spedisce in tutto

$$
2 \, \frac{n - 1}{n} \, G
$$

Con 8 GPU sono 1,75 volte $G$, con 64 appena 1,97. Non supera mai il doppio.

### Quanto si va più veloci

Se un passo richiede un secondo di calcoli e ogni scambio dura $c$ secondi, con $n$ GPU il guadagno è

$$
S(n) = \frac{1}{\frac{1}{n} + c}
$$

Il primo termine si riduce aggiungendo schede, il secondo no.

![La velocità al crescere delle GPU](figures/speed.it.svg)

*Con dati lenti, la linea rossa, oltre 4 GPU non cambia niente: tutte aspettano il disco.*

### Dividere il modello: sharding

Se il modello non entra, si taglia. Con lo **sharding** ogni GPU conserva solo una parte dei pesi, dei gradienti e delle medie di Adam. Quando serve un layer, i pezzi vengono raccolti per il tempo del calcolo e poi rilasciati.

![Copie complete o pezzi](figures/sharded.it.svg)

*Quattro GPU: da 112 GB su ognuna a 28. In cambio si comunica di più.*

In PyTorch si chiama **FSDP** (*fully sharded data parallel*); nella libreria DeepSpeed la stessa idea ha il nome di **ZeRO**.

## Scriviamo il codice

### Passo 1: il conto della memoria

Una moltiplicazione, per quattro modelli di dimensioni diverse.

```python
import copy
import torch
from torch import nn

def memory_gb(billions, bytes_each):                       # one billion bytes is one GB
    return billions * bytes_each

print("parameters  weights  gradients    Adam   total")
for name, b in (("100 M", 0.1), ("1 B", 1), ("7 B", 7), ("70 B", 70)):
    weights, grads, adam = memory_gb(b, 4), memory_gb(b, 4), memory_gb(b, 8)   # 32-bit numbers
    print(f"{name:10s} {weights:7.1f} {grads:10.1f} {adam:7.1f} {weights + grads + adam:7.1f} GB")
```
```text
parameters  weights  gradients    Adam   total
100 M          0.4        0.4     0.8     1.6 GB
1 B            4.0        4.0     8.0    16.0 GB
7 B           28.0       28.0    56.0   112.0 GB
70 B         280.0      280.0   560.0  1120.0 GB
```

Un modello da 100 milioni di parametri sta ovunque. Uno da 7 miliardi richiede 112 GB, più delle GPU comuni. Uno da 70 supera i **mille**. Fai questo conto prima di aprire qualsiasi listino di noleggio.

### Passo 2: un batch grande, a pezzi

Una rete piccola, 64 esempi. Calcoliamo il gradiente tutto insieme e poi in quattro gruppi. `copy.deepcopy` crea una copia indipendente della rete, così il confronto è alla pari.

```python
torch.manual_seed(0)
X, y = torch.randn(64, 20), torch.randn(64, 1)
base = nn.Sequential(nn.Linear(20, 32), nn.Tanh(), nn.Linear(32, 1))
loss_fn = nn.MSELoss()
gradient = lambda m: torch.cat([p.grad.flatten() for p in m.parameters()])

whole = copy.deepcopy(base)
loss_fn(whole(X), y).backward()

pieces = copy.deepcopy(base)                               # a small GPU: 16 examples at a time
for xb, yb in zip(X.chunk(4), y.chunk(4)):
    (loss_fn(pieces(xb), yb) / 4).backward()               # gradients add up by themselves
print("largest difference:", f"{(gradient(pieces) - gradient(whole)).abs().max():.0e}")
```
```text
largest difference: 3e-08
```

La differenza più grande è 0,00000003: solo gli arrotondamenti del computer. Il segreto è il `/ 4`: senza, otterresti la somma invece della media, e un passo quattro volte più lungo.

Una cautela: con i layer di **batch normalization**, che calcolano medie sul gruppo, l'uguaglianza non vale più, perché ogni gruppo è più piccolo.

### Passo 3: quattro GPU simulate

Quattro copie della rete, ognuna con il suo optimizer e i suoi 16 esempi. Dopo ogni backward si scambiano solo la media dei gradienti. In parallelo, una rete da sola con tutti i 64 esempi.

```python
workers = [copy.deepcopy(base) for _ in range(4)]          # four GPUs: same weights at the start
optimizers = [torch.optim.AdamW(m.parameters(), lr=0.01) for m in workers]
alone = copy.deepcopy(base)
opt = torch.optim.AdamW(alone.parameters(), lr=0.01)

for step in range(20):
    for m, o, xb, yb in zip(workers, optimizers, X.chunk(4), y.chunk(4)):
        o.zero_grad()
        loss_fn(m(xb), yb).backward()                      # each one on its own examples
    for ps in zip(*(m.parameters() for m in workers)):
        mean = torch.stack([p.grad for p in ps]).mean(0)   # the only moment they talk
        for p in ps: p.grad = mean.clone()
    for o in optimizers: o.step()
    opt.zero_grad(); loss_fn(alone(X), y).backward(); opt.step()

weights = lambda m: torch.cat([p.detach().flatten() for p in m.parameters()])
equal = all(torch.equal(weights(workers[0]), weights(m)) for m in workers)
print("the four copies are equal:", equal)
print("distance from a single GPU:", f"{(weights(workers[0]) - weights(alone)).abs().max():.0e}")
```
```text
the four copies are equal: True
distance from a single GPU: 3e-07
```

Dopo 20 passi le quattro copie hanno pesi **identici**, senza esserseli mai scambiati: stesso punto di partenza e stesse correzioni portano allo stesso arrivo. E sono uguali alla rete singola, a parte 0,0000003.

Per questo basta scambiarsi i gradienti. Ma l'equilibrio è delicato: se una sola copia parte da pesi diversi o salta un passo, si separano e nessuno avvisa.

### Passo 4: l'anello

Tre lavoratori, un gradiente diviso in tre pezzi. In due giri tutti hanno la somma completa.

```python
def ring(values):                                          # values[w][c]: worker w, piece c
    n, table = len(values), [row[:] for row in values]
    for step in range(n - 1):                              # first round: add up
        moving = [((w + 1) % n, (w - step) % n, table[w][(w - step) % n]) for w in range(n)]
        for to, piece, v in moving: table[to][piece] += v
    for step in range(n - 1):                              # second round: hand out the totals
        moving = [((w + 1) % n, (w + 1 - step) % n, table[w][(w + 1 - step) % n]) for w in range(n)]
        for to, piece, v in moving: table[to][piece] = v
    return table

print(ring([[1, 2, 3], [10, 20, 30], [100, 200, 300]]))
for n in (2, 8, 64):
    print(f"{n:2d} GPUs: each sends {2 * (n - 1) / n:.2f} times the gradient, "
          f"a central server would receive {n}")
```
```text
[[111, 222, 333], [111, 222, 333], [111, 222, 333]]
 2 GPUs: each sends 1.00 times the gradient, a central server would receive 2
 8 GPUs: each sends 1.75 times the gradient, a central server would receive 8
64 GPUs: each sends 1.97 times the gradient, a central server would receive 64
```

Nel primo giro ogni pezzo passa di mano in mano e si accumula. Nel secondo i totali vengono distribuiti. `%` è il resto della divisione: dopo l'ultimo lavoratore si torna al primo, ed è questo che chiude l'anello.

Con 64 GPU ognuna spedisce circa il doppio del gradiente. Un server centrale dovrebbe riceverne 64 copie.

### Passo 5: la velocità vera

Un modello semplice: un secondo di calcoli, 0,05 di comunicazione. Nell'ultima colonna i dati impiegano 0,3 secondi ad arrivare, qualunque sia il numero di GPU.

```python
def step_time(gpus, work=1.0, talk=0.05, data=0.0):        # seconds, for the same total batch
    return max(work / gpus + (talk if gpus > 1 else 0), data)

print("GPUs   ideal   real   slow data")
for n in (1, 2, 4, 8, 16, 64):
    real, slow = step_time(1) / step_time(n), step_time(1, data=0.3) / step_time(n, data=0.3)
    print(f"{n:4d} {n:6d}x {real:5.1f}x {slow:8.1f}x")
```
```text
GPUs   ideal   real   slow data
   1      1x   1.0x      1.0x
   2      2x   1.8x      1.8x
   4      4x   3.3x      3.3x
   8      8x   5.7x      3.3x
  16     16x   8.9x      3.3x
  64     64x  15.2x      3.3x
```

Con 8 GPU vai 5,7 volte più veloce. Con 64 appena 15,2: paghi 64 schede e ne sfrutti un quarto. Se i dati sono lenti, il limite è 3,3 già con quattro.

I numeri sono inventati, la forma no. Per il tuo caso misura il tempo di un passo con 1, 2 e 4 GPU: dalla curva capisci dove conviene fermarsi.

### Passo 6: copie o pezzi

I 112 GB del modello da 7 miliardi, con le due strategie.

```python
def per_gpu(billions, gpus, sharded):                      # weights, gradients and Adam
    return billions * 16 / (gpus if sharded else 1)

for gpus in (1, 4, 8):
    print(f"7 B on {gpus} GPUs: copies {per_gpu(7, gpus, False):5.0f} GB each, "
          f"divided {per_gpu(7, gpus, True):5.0f} GB each")
```
```text
7 B on 1 GPUs: copies   112 GB each, divided   112 GB each
7 B on 4 GPUs: copies   112 GB each, divided    28 GB each
7 B on 8 GPUs: copies   112 GB each, divided    14 GB each
```

Con le copie, aggiungere GPU non libera **niente**. Dividendo, con 8 schede bastano 14 GB ciascuna, più le attivazioni e il layer raccolto in quel momento.

### Passo 7: ricalcolare invece di conservare

Per ridurre le attivazioni c'è un altro trucco, l'**activation checkpointing**: se ne conserva solo qualcuna, e le altre si ricalcolano durante il backward. Qui misuriamo davvero quanti dati PyTorch mette da parte.

```python
from torch.utils.checkpoint import checkpoint_sequential

def saved_mb(run):                                         # what is kept waiting for backward()
    seen = {}
    def keep(t):
        seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
        out = run()
    return sum(seen.values()) / 1e6, out

deep = nn.Sequential(*[layer for _ in range(16) for layer in (nn.Linear(256, 256), nn.Tanh())])
params = sum(p.numel() * 4 for p in deep.parameters()) / 1e6
batch = torch.randn(2048, 256)
normal, out = saved_mb(lambda: deep(batch))
out.sum().backward(); g1 = gradient(deep).clone(); deep.zero_grad()
light, out = saved_mb(lambda: checkpoint_sequential(deep, 4, batch, use_reentrant=False))
out.sum().backward()
print(f"normal {normal:.0f} MB, with checkpointing {light:.0f} MB (weights: {params:.0f} MB)")
print("same gradients:", torch.allclose(g1, gradient(deep)))
```
```text
normal 40 MB, with checkpointing 18 MB (weights: 4 MB)
same gradients: True
```

Da 40 a 18 MB, meno della metà, con gradienti identici. Il prezzo è il tempo: una parte del forward si fa due volte. Nonostante il nome, non ha niente a che vedere con i checkpoint che si salvano su disco.

`saved_tensors_hooks` è uno strumento per curiosi: chiama una nostra funzione ogni volta che PyTorch conserva un tensore, e noi contiamo i byte.

Per eseguirlo: `python learn.py run 54`.

## In produzione

### Prima di aggiungere una GPU

Prova in quest'ordine, e fermati appena basta:

1. **Mixed precision**: calcoli e attivazioni a 16 bit. Meno memoria e più velocità;
2. **Gradient accumulation**: batch più piccoli, stesso risultato;
3. **Activation checkpointing**: meno memoria, un po' più di tempo;
4. **LoRA**, se parti da un modello già addestrato: si allenano solo piccole aggiunte, quindi gradienti e medie di Adam quasi spariscono;
5. **Data parallel**, se il modello entra ma è lento;
6. **Sharding**, se non entra comunque.

### DDP: che cosa cambia nel tuo codice

Il training loop resta lo stesso. Si aggiungono poche righe:

```python
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

dist.init_process_group("nccl")                    # the processes find each other
gpu = int(os.environ["LOCAL_RANK"])                # which card is mine?
torch.cuda.set_device(gpu)
model = DDP(MyModel().to(gpu), device_ids=[gpu])

sampler = DistributedSampler(dataset)              # each process gets different examples
loader = DataLoader(dataset, batch_size=32, sampler=sampler, num_workers=8)

for epoch in range(epochs):
    sampler.set_epoch(epoch)                       # without this the order never changes
    train_one_epoch(model, loader)                 # backward() also averages the gradients
    if dist.get_rank() == 0:                       # only one of them writes the file
        torch.save(model.module.state_dict(), "model.pt")
dist.destroy_process_group()
```
```bash
torchrun --nproc_per_node=4 train.py               # starts four copies of the program
```

`torchrun` avvia un processo per GPU. Ognuno ha un numero, il **rank**. Il batch di 32 è **per GPU**: quello complessivo è 128. Con un batch più grande di solito serve un learning rate più alto, con un warmup.

### FSDP: tagliare layer per layer

```python
from torch.distributed.fsdp import fully_shard

for layer in model.layers:
    fully_shard(layer)
fully_shard(model)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)   # after sharding, not before
```

L'optimizer va creato **dopo**, altrimenti terrebbe le medie dei pesi interi. Per salvare un modello diviso si usa `torch.distributed.checkpoint`, che scrive ogni pezzo e permette di ripartire anche con un numero diverso di GPU.

### Prima una prova da un minuto

Non lanciare subito il training vero. Avvia cento passi su due GPU con pochi dati e controlla tre cose: la loss è quasi uguale a quella su una GPU sola con lo stesso batch complessivo, tutte le schede lavorano sopra il 90%, il checkpoint si salva **e si ricarica**. Un minuto di prova evita di scoprire il problema dopo una notte di macchine accese.

### Il conto

Quello che paghi è

$$
\text{costo} = \text{ore} \times \text{numero di GPU} \times \text{prezzo orario}
$$

Con 8 GPU che vanno 5,7 volte più veloci spendi $8 / 5{,}7 \approx 1{,}4$ volte tanto per finire prima. A volte vale la pena, a volte no: dipende da chi aspetta.

Le macchine **spot** costano molto meno, ma possono essere richieste indietro in qualsiasi momento. Vanno bene solo se salvi un checkpoint spesso e sai ripartire. SageMaker gestisce questa parte: con l'opzione *managed spot training* copia i checkpoint su S3 e riavvia il lavoro dopo un'interruzione. Quello che c'è scritto **dentro** il checkpoint, però, è compito tuo: è l'ultimo passo della lezione sul training loop.

## Errori tipici

**Tutte le GPU vedono gli stessi esempi.** Senza `DistributedSampler` ogni processo legge tutto il dataset. Paghi quattro GPU per fare quattro volte la stessa cosa.

**Lo stesso ordine a ogni epoca.** Dimenticare `set_epoch` non dà errori, solo un modello un po' peggiore. È una delle sviste più comuni.

**Tutto si blocca, senza messaggi.** Un processo ha avuto un errore o ha un batch in meno, e gli altri aspettano per sempre i suoi gradienti. Guarda i log di **ogni** rank, non solo dello zero.

**La metrica è di una sola GPU.** Ognuna valuta la sua fetta di dati. Per il numero vero bisogna sommare risposte giuste e totali di tutte, poi dividere.

**Quattro processi scrivono lo stesso file.** Il checkpoint si rovina. Scrive solo il rank 0, oppure si usa il salvataggio distribuito.

**Passi subito a più macchine.** Tra due computer la rete è molto più lenta che tra due GPU della stessa scatola. Prima riempi bene una macchina.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Attivazioni | I risultati intermedi dei layer, conservati per il backward |
| Gradient accumulation | Più backward su gruppi piccoli, poi un solo step |
| Data parallel (DDP) | Stesso modello su ogni GPU, esempi diversi |
| All-reduce | L'operazione con cui tutti ottengono la somma dei valori di tutti |
| Sharding | Dividere pesi, gradienti e stato di Adam tra le GPU |
| FSDP, ZeRO | I nomi dello sharding in PyTorch e in DeepSpeed |
| Activation checkpointing | Ricalcolare le attivazioni invece di conservarle |
| Rank | Il numero di ogni processo, a partire da zero |
| torchrun | Il comando che avvia un processo per GPU |
| Istanza spot | Una macchina scontata che può essere interrotta |

## Esercizio: Dividere un batch senza cambiare il risultato

- **`accumulate`** calcola il gradiente di un batch grande un pezzo alla volta. L'ultimo pezzo può essere più piccolo: con 10 esempi a gruppi di 4 ottieni 4, 4 e 2. Una media semplice dei tre darebbe troppo peso agli ultimi due. *Suggerimento: moltiplica la loss di ogni pezzo per `len(xb) / len(x)` prima del backward.*
- **`shard`** decide quali esempi vede ogni GPU in un'epoca, come `DistributedSampler`. Tutte mescolano nello stesso modo, con seed `seed + epoch`, poi ognuna prende un indice ogni `workers`. Se il conto non torna, si ripetono i primi indici finché tutte ne hanno lo stesso numero, altrimenti qualcuna aspetterebbe per sempre. *Suggerimento: `order[rank::workers]`.*
- **`ring_allreduce`** simula l'anello della lezione: `n - 1` giri per sommare, `n - 1` per distribuire i totali. Ogni lavoratore manda un solo pezzo per giro, e solo al vicino di destra. *Suggerimento: prepara **prima** tutti i messaggi del giro e consegnali dopo, perché nella realtà partono insieme.*

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 54
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Quanta memoria serve per addestrare un modello da 3 miliardi di parametri con Adam a 32 bit? E su 4 GPU con sharding? *Suggerimento: $3 \cdot 16 = 48$ GB, poi diviso 4. Attivazioni escluse.*
2. **La svista del `/ 4`.** Toglilo nel passo 2 e confronta la lunghezza dei due gradienti. *Suggerimento: `gradient(pieces).norm() / gradient(whole).norm()` deve dare 4.*
3. **Una copia ribelle.** Nel passo 3 dai alla quarta copia pesi iniziali diversi. Dopo 20 passi si riavvicina alle altre? *Suggerimento: riceve le stesse correzioni, ma da un altro punto di partenza.*
4. **Dove ti fermi?** Con `talk=0.02` calcola velocità e costo relativo per 1, 2, 4, 8, 16 e 32 GPU. Quante ne useresti se il doppio della spesa è il massimo accettabile? *Suggerimento: costo relativo = GPU diviso velocità.*

**Hai finito quando**, dati un modello, una scheda e una scadenza, sai dire in cinque minuti se entra, quale tecnica usare per prima, quante GPU servono e quanto costerà all'incirca.

## Mettiti alla prova

**1. Un modello da 7 miliardi di parametri pesa 28 GB a 32 bit. Perché addestrarlo ne richiede almeno 112?**

- **A.** Perché i dati di training pesano tanto
- **B.** Perché servono anche i gradienti e le due medie che Adam conserva per ogni peso
- **C.** Perché PyTorch spreca memoria

<details>
<summary>Risposta</summary>

**B.** 28 per i pesi, 28 per i gradienti, 56 per Adam. E mancano ancora i risultati intermedi dei layer.

</details>

**2. In memoria entrano solo 16 esempi, ma vuoi correggere i pesi come se fossero 64. Che cosa fai?**

- **A.** Quattro backward su gruppi da 16, poi un solo step
- **B.** Quattro step con un learning rate più basso
- **C.** Compri tre GPU

<details>
<summary>Risposta</summary>

**A.** Si chiama gradient accumulation. La lezione mostra che il gradiente è identico a quello del batch intero.

</details>

**3. Quattro GPU con DistributedDataParallel. Quanta memoria libera guadagni su ognuna?**

- **A.** Tre quarti
- **B.** La metà
- **C.** Nessuna: ogni GPU tiene una copia intera del modello

<details>
<summary>Risposta</summary>

**C.** DDP divide gli esempi, non il modello. Per dividere il modello serve lo sharding, come FSDP.

</details>

**4. Passi da 4 a 8 GPU e la velocità non cambia. Qual è la causa più probabile?**

- **A.** Le GPU nuove sono difettose
- **B.** I dati arrivano troppo lentamente, quindi le GPU aspettano
- **C.** Il learning rate è sbagliato

<details>
<summary>Risposta</summary>

**B.** Il pezzo più lento decide il ritmo. Se è la preparazione dei dati, altre GPU aumentano solo il conto.

</details>

**5. Hai un modello che entra in una GPU e un training di sei ore. Che cosa conviene?**

- **A.** Restare su una GPU e ottimizzare quella
- **B.** Usare 64 GPU
- **C.** Dividere il modello con FSDP

<details>
<summary>Risposta</summary>

**A.** Più macchine vuol dire più cose che si rompono. Si passa a più GPU quando la memoria o il tempo obbligano.

</details>

## Per approfondire

- [PyTorch: Getting Started with Distributed Data Parallel](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [PyTorch: Getting Started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [AWS: Managed Spot Training in SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html)

---

[← 53. Leggere un paper e rifarne l'esperimento](../53-reading-papers/README.it.md) &nbsp;·&nbsp; [55. Addestrare un modello grande: budget, dati, guasti →](../55-large-model-training/README.it.md)
