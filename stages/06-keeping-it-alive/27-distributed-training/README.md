[ML Engineer from scratch](../../../README.md) / [Keeping it alive](../README.md)

# Training on several GPUs

Data parallelism, gradient accumulation and when it is worth it.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 70 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-keeping-it-alive/27-distributed-training/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/distributed-training)

## Why you need it

Sooner or later a training run takes too long or does not fit in memory. Adding GPUs looks like the obvious answer, but brings communication costs, failures and complexity. Knowing what is split, and what is copied, saves you from paying for four cards to go as fast as one and a half.

## How it works

There are two different problems.

**Too slow → data parallelism (DDP).** Each GPU holds a copy of the model and a slice of the batch. After the backward pass GPUs average their gradients (*all-reduce*) and update identically: copies stay the same. It is mathematically equivalent to one larger batch.

**Too large → split the state.** FSDP and ZeRO spread weights, gradients and optimiser state, and reassemble each layer only when needed. More aggressive techniques split single matrices or groups of layers.

Before either, on a single GPU: mixed precision, gradient accumulation, activation checkpointing (recompute them instead of storing them).

## Build it

We check the equivalence on CPU: a full batch, four simulated "GPUs" and accumulation give the same gradient. Then a memory estimate.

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

Run it: `python learn.py run 27`. On a laptop CPU it prints (times will differ):

```text
4 workers == full batch   : True
accumulation == full batch: True
7B parameters, 1 GPU             84.0 GB per GPU
7B parameters, 4 GPUs, DDP       84.0 GB per GPU
7B parameters, 4 GPUs, sharded   21.0 GB per GPU
speed-up on 8 GPUs: ideal 8, with communication 7.4, with a slow data loader 2.5
```

## In production

In PyTorch the normal route is `torchrun` with `DistributedDataParallel`, a distributed sampler and a shared directory for checkpoints; libraries such as Accelerate or Lightning hide most details. With larger batches revisit the learning rate and warm it up. Machines fail: save often and rehearse resuming. To adapt an LLM, before renting eight GPUs ask whether QLoRA on one would do.

## Where it breaks

- **The same data on every GPU.** Without a distributed sampler you pay four times for the same work.
- **Metrics computed on one GPU only.** They must be aggregated across processes.
- **The bottleneck is the disk.** If the GPU waits for images to decode, more GPUs will wait alongside it.

## Exercise: Big batches on small memory

Gradient accumulation and data parallelism are the same idea: split a batch, then combine the gradients. Both share the same bug, a plain average of parts of different size. Implement them so the result is identical to one big batch.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 27
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a real single-GPU training run and profile where time goes. **Done when** you have made it at least 1.5 times faster **without** adding hardware and can estimate what two GPUs would gain you.

## Check your understanding

**1. The model does not fit in one GPU's memory. Does DDP help?**

- **A.** Yes, it splits the model
- **B.** Yes, it compresses weights
- **C.** No: every GPU holds a full copy

<details>
<summary>Answer</summary>

**C.** To split weights and optimiser state you need FSDP or similar.

</details>

**2. Simulating a batch 4 times larger on one GPU is done with…**

- **A.** gradient accumulation
- **B.** four epochs
- **C.** a lower learning rate

<details>
<summary>Answer</summary>

**A.** You add up the gradients of four small batches before updating.

</details>

## Go deeper

- [PyTorch: Distributed overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)

---

[← 26. Quantization: the same weights in fewer bits](../26-quantization/README.md) &nbsp;·&nbsp; [Back to the course →](../../../README.md)
