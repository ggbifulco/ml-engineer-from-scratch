[ML Engineer from scratch](../../../README.it.md) / [Monitorare e migliorare](../README.it.md)

# Training su più GPU

Data parallelism, gradient accumulation e quando ne vale davvero la pena.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/27-distributed-training/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/distributed-training)

## A cosa serve

Prima o poi un training dura troppo o non entra in memoria. Aggiungere GPU sembra la risposta ovvia, ma porta con sé costi di comunicazione, guasti e complessità. Se capisci che cosa viene diviso e che cosa viene copiato, eviti di pagare quattro schede per andare veloce come con una e mezza.

## Come funziona

I problemi possibili sono due, e sono diversi.

**Troppo lento → data parallelism (DDP).** Ogni GPU ha una copia del modello e una parte del batch. Dopo il backward le GPU fanno la media dei gradienti (*all-reduce*) e aggiornano i pesi allo stesso modo, quindi le copie restano identiche. Matematicamente equivale a usare un unico batch più grande.

**Troppo grande → dividere lo stato.** FSDP e ZeRO distribuiscono pesi, gradienti e stato dell'optimizer, e ricompongono ogni layer solo quando serve. Tecniche più spinte dividono le singole matrici o gruppi di layer.

Prima ancora, su una sola GPU puoi provare mixed precision, gradient accumulation e activation checkpointing (ricalcolare le attivazioni invece di tenerle in memoria).

## Scriviamo il codice

Verifichiamo l'equivalenza su CPU: un batch intero, quattro "GPU" simulate e la gradient accumulation producono lo stesso gradiente. Poi stimiamo la memoria necessaria.

```python
import copy, torch
from torch import nn
torch.manual_seed(0)

X, y = torch.randn(64, 20), torch.randn(64, 1)
base = nn.Sequential(nn.Linear(20, 32), nn.Tanh(), nn.Linear(32, 1))
loss_fn = nn.MSELoss()
grads = lambda m: torch.cat([p.grad.flatten() for p in m.parameters()])

full = copy.deepcopy(base); loss_fn(full(X), y).backward()

workers = [copy.deepcopy(base) for _ in range(4)]                  # DDP: same weights, different data
for m, xb, yb in zip(workers, X.chunk(4), y.chunk(4)): loss_fn(m(xb), yb).backward()
all_reduce = torch.stack([grads(m) for m in workers]).mean(0)

acc = copy.deepcopy(base)                                          # accumulation: one device, four steps
for xb, yb in zip(X.chunk(4), y.chunk(4)): (loss_fn(acc(xb), yb) / 4).backward()

print("4 workers == full batch   :", torch.allclose(all_reduce, grads(full), atol=1e-6))
print("accumulation == full batch:", torch.allclose(grads(acc), grads(full), atol=1e-6))

def training_memory(params_b, weight_bytes=2, grad_bytes=2, adam_bytes=8, gpus=1, sharded=False):
    """GB per GPU for weights, gradients and Adam's two float32 moments. Activations come on top."""
    total = params_b * (weight_bytes + grad_bytes + adam_bytes)
    return total / gpus if sharded else total
for label, kw in {"1 GPU": {}, "4 GPUs, DDP": dict(gpus=4), "4 GPUs, sharded": dict(gpus=4, sharded=True)}.items():
    print(f"7B parameters, {label:16s} {training_memory(7, **kw):5.1f} GB per GPU")

def speedup(n, compute=1.0, comm=0.08): return n * compute / (compute + (comm * (n > 1)))
def with_slow_loader(n, compute=1.0, load=0.4): return max(compute, load) / max(compute / n, load)
print("speed-up on 8 GPUs: ideal 8, with communication %.1f, with a slow data loader %.1f" % (speedup(8), with_slow_loader(8)))
```

Per eseguirlo: `python learn.py run 27`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
4 workers == full batch   : True
accumulation == full batch: True
7B parameters, 1 GPU             84.0 GB per GPU
7B parameters, 4 GPUs, DDP       84.0 GB per GPU
7B parameters, 4 GPUs, sharded   21.0 GB per GPU
speed-up on 8 GPUs: ideal 8, with communication 7.4, with a slow data loader 2.5
```

## In produzione

In PyTorch di solito si usano `torchrun` con `DistributedDataParallel`, un distributed sampler e una cartella condivisa per i checkpoint; librerie come Accelerate e Lightning nascondono gran parte dei dettagli. Con batch più grandi il learning rate va rivisto e serve un warm-up. Le macchine si guastano: salva spesso e prova davvero a riprendere il training. E prima di noleggiare otto GPU per il fine-tuning di un LLM, chiediti se non basti QLoRA su una sola.

## Errori tipici

- **Gli stessi dati su ogni GPU.** Senza un distributed sampler paghi quattro volte per lo stesso lavoro.
- **Metriche calcolate su una sola GPU.** Vanno aggregate tra tutti i processi.
- **Il collo di bottiglia è il disco.** Se la GPU aspetta che le immagini vengano decodificate, aggiungendone altre avrai solo più GPU in attesa.

## Esercizio: Batch grandi con poca memoria

La gradient accumulation e il data parallelism si basano sulla stessa idea: dividere un batch e poi combinare i gradienti. Hanno in comune anche l'errore tipico, cioè fare la media semplice di parti con dimensioni diverse. Implementali in modo che il risultato sia identico a quello di un unico batch grande.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 27
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un training reale su una GPU e fai il profiling per capire dove va il tempo. **Hai finito quando** l'hai reso almeno 1,5 volte più veloce **senza** aggiungere hardware e sai stimare quanto guadagneresti con due GPU.

## Mettiti alla prova

**1. Il modello non entra nella memoria di una GPU. DDP è utile?**

- **A.** Sì, divide il modello
- **B.** Sì, comprime i pesi
- **C.** No: ogni GPU tiene una copia intera del modello

<details>
<summary>Risposta</summary>

**C.** Per dividere i pesi e lo stato dell'optimizer serve FSDP o qualcosa di simile.

</details>

**2. Come si simula un batch 4 volte più grande su una sola GPU?**

- **A.** Con la gradient accumulation
- **B.** Facendo quattro epoche
- **C.** Abbassando il learning rate

<details>
<summary>Risposta</summary>

**A.** Si accumulano i gradienti di quattro batch piccoli prima di aggiornare i pesi.

</details>

## Per approfondire

- [PyTorch: Distributed overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)

---

[← 26. Quantizzazione: gli stessi pesi in meno bit](../26-quantization/README.it.md) &nbsp;·&nbsp; [Torna al corso →](../../../README.it.md)
