[ML Engineer from scratch](../../../README.it.md) / [Tenerlo vivo](../README.it.md)

# Addestrare su più GPU

Parallelismo sui dati, accumulo dei gradienti e quando conviene davvero.

[English](README.md) · Italiano &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/27-distributed-training/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/distributed-training)

## Perché ti serve

Prima o poi un addestramento dura troppo o non entra in memoria. Aggiungere GPU sembra la risposta ovvia, ma porta costi di comunicazione, guasti e complessità. Capire cosa si divide, e cosa si copia, evita di pagare quattro schede per andare veloci come una e mezza.

## Come funziona

Ci sono due problemi diversi.

**Troppo lento → parallelismo sui dati (DDP).** Ogni GPU ha una copia del modello e una fetta del batch. Dopo il backward le GPU fanno la media dei gradienti (*all-reduce*) e aggiornano allo stesso modo: le copie restano identiche. È matematicamente equivalente a un batch unico più grande.

**Troppo grande → dividere lo stato.** FSDP e ZeRO distribuiscono pesi, gradienti e stato dell'ottimizzatore, e ricompongono ogni layer solo quando serve. Tecniche più spinte dividono singole matrici o gruppi di layer.

Prima di entrambe, su una sola GPU: precisione mista, accumulo dei gradienti, checkpointing delle attivazioni (ricalcolarle invece di conservarle).

## Costruiscilo

Verifichiamo l'equivalenza sulla CPU: un batch intero, quattro "GPU" simulate e l'accumulo producono lo stesso gradiente. Poi una stima di memoria.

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

Eseguilo: `python learn.py run 27`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
4 workers == full batch   : True
accumulation == full batch: True
7B parameters, 1 GPU             84.0 GB per GPU
7B parameters, 4 GPUs, DDP       84.0 GB per GPU
7B parameters, 4 GPUs, sharded   21.0 GB per GPU
speed-up on 8 GPUs: ideal 8, with communication 7.4, with a slow data loader 2.5
```

## In produzione

In PyTorch il percorso normale è `torchrun` con `DistributedDataParallel`, un campionatore distribuito e una directory condivisa per i checkpoint; librerie come Accelerate o Lightning nascondono gran parte dei dettagli. Con batch più grandi il learning rate va rivisto e serve un riscaldamento. Le macchine si guastano: salva spesso e prova la ripresa. Per adattare un LLM, prima di affittare otto GPU chiediti se QLoRA su una sola non basti.

## Dove si rompe

- **Stessi dati su ogni GPU.** Senza campionatore distribuito paghi quattro volte per lo stesso lavoro.
- **Metriche calcolate su una sola GPU.** Vanno aggregate tra tutti i processi.
- **Il collo di bottiglia è il disco.** Se la GPU aspetta immagini da decodificare, altre GPU aspetteranno insieme a lei.

## Esercizio: Batch grandi su poca memoria

L'accumulo dei gradienti e il parallelismo sui dati sono la stessa idea: dividi un batch, poi combina i gradienti. Condividono anche lo stesso errore, una media semplice di parti di dimensione diversa. Implementali in modo che il risultato sia identico a un unico grande batch.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 27
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un addestramento reale su una GPU e profila dove va il tempo. **È fatto quando** lo hai reso almeno 1,5 volte più veloce **senza** aggiungere hardware e puoi stimare quanto guadagneresti con due GPU.

## Controlla di aver capito

**1. Il modello non entra nella memoria di una GPU. DDP aiuta?**

- **A.** Sì, divide il modello
- **B.** Sì, comprime i pesi
- **C.** No: ogni GPU tiene una copia intera

<details>
<summary>Risposta</summary>

**C.** Per dividere pesi e stato dell'ottimizzatore serve FSDP o simili.

</details>

**2. Simulare un batch 4 volte più grande su una sola GPU si fa con…**

- **A.** l'accumulo dei gradienti
- **B.** quattro epoche
- **C.** un learning rate più basso

<details>
<summary>Risposta</summary>

**A.** Sommi i gradienti di quattro piccoli batch prima di aggiornare.

</details>

## Per approfondire

- [PyTorch: Distributed overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)

---

[← 26. Quantizzazione: gli stessi pesi in meno bit](../26-quantization/README.it.md) &nbsp;·&nbsp; [Torna al corso →](../../../README.it.md)
