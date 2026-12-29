[ML Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Distributed training: when one GPU is not enough

The model does not fit in memory, or training takes a month. You find out where the gigabytes go, how work is split among several GPUs and why twice the cards do not make you twice as fast.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 135 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/54-distributed-training/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/distributed-training)

## Why you need it

You start training and after three seconds `CUDA out of memory` appears. The model weighs 28 GB, the card has 24. You reduce the batch to one: same error. Or the model fits, but the estimate says it will finish in twenty-six days.

They are two different problems, and must be kept apart:

- **there is no room**: the model does not fit;
- **there is no time**: the model fits, but it is slow.

The solution to both seems to be "more GPUs", but the techniques are not the same, and taking the wrong road is expensive: a machine with eight powerful GPUs can cost tens of euros per hour. Before renting it, it pays to understand what it will be doing.

In this lesson you will simulate everything on your computer, without a GPU, because the ideas are made of sums and averages. You will learn:

- where memory goes during training;
- to get a large batch out of a small card;
- how several GPUs stay in sync;
- how much speed to really expect;
- to split a model that does not fit anywhere.

## How it works

### Where the gigabytes go

To **use** a model you need the weights. To **train** it you need much more. Each 32-bit number takes 4 bytes, and for each parameter you keep in memory:

| What | Bytes per parameter |
|---|--:|
| The weight | 4 |
| Its gradient | 4 |
| Adam's two averages | 8 |
| **Total** | **16** |

With $N$ parameters:

$$
\text{memory} \approx 16 \, N \text{ bytes}
$$

A billion bytes is a gigabyte, so the mental calculation is easy: **16 GB for every billion parameters**.

![The memory for a 7-billion model](figures/memory.en.svg)

*With a 24 GB card not even the weights fit. With an 80 GB one Adam does not.*

On top of these come the **activations**, the intermediate results of each layer: during the forward pass they must be kept, because the backward pass will need them. They depend on the batch size and on the length of the texts or images.

### A large batch from a small card

The loss of a batch is an average, and the gradient of an average is the average of the gradients. So, splitting 64 examples into 4 groups of 16:

$$
\nabla L = \frac{1}{4}\left( \nabla L_1 + \nabla L_2 + \nabla L_3 + \nabla L_4 \right)
$$

$\nabla L_k$ is the gradient computed on group $k$. You can do **one group at a time**, letting the gradients add up, and correct the weights only at the end. It is **gradient accumulation**.

![Four small batches and a single correction](figures/accumulate.en.svg)

*Less memory for the activations, same result. The time does not go down.*

### Splitting the examples: data parallel

The same formula works if the four groups are computed by four GPUs **together**. Each has a full copy of the model, works on its own examples, then they all exchange the gradients and take the average.

![Four GPUs with the same model](figures/ddp.en.svg)

*Equal weights at the start, equal gradients after the average: the copies stay identical forever.*

In PyTorch it is called **DistributedDataParallel** (DDP). It solves the problem of **time**, not that of room: each GPU must hold everything.

### Agreeing without a boss

How do you average billions of numbers scattered over 8 cards? Sending them all to a single one would clog it. The **all-reduce** operation can be done by passing the pieces around a ring: each one talks only to its neighbour.

![The ring and the central server](figures/ring.en.svg)

*In the ring the work of each one hardly depends on how many they are.*

With $n$ GPUs and a gradient of size $G$, each sends in total

$$
2 \, \frac{n - 1}{n} \, G
$$

With 8 GPUs it is 1.75 times $G$, with 64 just 1.97. It never exceeds double.

### How much faster you go

If a step takes one second of calculations and each exchange lasts $c$ seconds, with $n$ GPUs the gain is

$$
S(n) = \frac{1}{\frac{1}{n} + c}
$$

The first term shrinks when you add cards, the second does not.

![Speed as the GPUs grow](figures/speed.en.svg)

*With slow data, the red line, beyond 4 GPUs nothing changes: they all wait for the disk.*

### Splitting the model: sharding

If the model does not fit, you cut it. With **sharding** each GPU keeps only a part of the weights, of the gradients and of Adam's averages. When a layer is needed, the pieces are gathered for the time of the calculation and then released.

![Full copies or pieces](figures/sharded.en.svg)

*Four GPUs: from 112 GB on each to 28. In exchange you communicate more.*

In PyTorch it is called **FSDP** (fully sharded data parallel); in the DeepSpeed library the same idea goes by the name of **ZeRO**.

## Build it

### Step 1: the memory bill

A multiplication, for four models of different sizes.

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

A model with 100 million parameters fits anywhere. One with 7 billion needs 112 GB, more than common GPUs have. One with 70 goes beyond **a thousand**. Do this sum before opening any rental price list.

### Step 2: a large batch, in pieces

A small network, 64 examples. We compute the gradient all at once and then in four groups. `copy.deepcopy` creates an independent copy of the network, so the comparison is fair.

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

The largest difference is 0.00000003: just the computer's rounding. The secret is the `/ 4`: without it you would get the sum instead of the average, and a step four times longer.

One caution: with **batch normalisation** layers, which compute averages over the group, the equality no longer holds, because each group is smaller.

### Step 3: four simulated GPUs

Four copies of the network, each with its own optimizer and its 16 examples. After each backward pass they exchange only the average of the gradients. In parallel, a single network with all 64 examples.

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

After 20 steps the four copies have **identical** weights, without ever exchanging them: same starting point and same corrections lead to the same arrival. And they equal the single network, apart from 0.0000003.

That is why exchanging gradients is enough. But the balance is delicate: if a single copy starts from different weights or skips a step, they drift apart and nobody warns you.

### Step 4: the ring

Three workers, a gradient split into three pieces. In two rounds everyone has the full sum.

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

In the first round each piece passes from hand to hand and accumulates. In the second the totals are handed out. `%` is the remainder of the division: after the last worker you go back to the first, and this is what closes the ring.

With 64 GPUs each one sends about twice the gradient. A central server would have to receive 64 copies.

### Step 5: the real speed

A simple model: one second of calculations, 0.05 of communication. In the last column the data take 0.3 seconds to arrive, whatever the number of GPUs.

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

With 8 GPUs you go 5.7 times faster. With 64 just 15.2: you pay for 64 cards and use a quarter of them. If the data are slow, the limit is 3.3 already with four.

The numbers are made up, the shape is not. For your case measure the time of one step with 1, 2 and 4 GPUs: the curve tells you where it pays to stop.

### Step 6: copies or pieces

The 112 GB of the 7-billion model, with the two strategies.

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

With copies, adding GPUs frees **nothing**. By splitting, with 8 cards 14 GB each are enough, plus the activations and the layer gathered at that moment.

### Step 7: recomputing instead of storing

To reduce the activations there is another trick, **activation checkpointing**: you keep only some, and compute the others again during the backward pass. Here we really measure how much data PyTorch sets aside.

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

From 40 to 18 MB, less than half, with identical gradients. The price is time: part of the forward pass is done twice. Despite the name, it has nothing to do with the checkpoints you save to disk.

`saved_tensors_hooks` is a tool for the curious: it calls a function of ours every time PyTorch keeps a tensor, and we count the bytes.

Run it: `python learn.py run 54`.

## In production

### Before adding a GPU

Try in this order, and stop as soon as it is enough:

1. **Mixed precision**: calculations and activations at 16 bits. Less memory and more speed;
2. **Gradient accumulation**: smaller batches, same result;
3. **Activation checkpointing**: less memory, a bit more time;
4. **LoRA**, if you start from a model already trained: only small additions are trained, so gradients and Adam's averages almost disappear;
5. **Data parallel**, if the model fits but is slow;
6. **Sharding**, if it still does not fit.

### DDP: what changes in your code

The training loop stays the same. You add a few lines:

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

`torchrun` starts one process per GPU. Each has a number, the **rank**. The batch of 32 is **per GPU**: the overall one is 128. With a larger batch you usually need a higher learning rate, with a warmup.

### FSDP: cutting layer by layer

```python
from torch.distributed.fsdp import fully_shard

for layer in model.layers:
    fully_shard(layer)
fully_shard(model)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)   # after sharding, not before
```

The optimizer must be created **afterwards**, otherwise it would keep the averages of the whole weights. To save a split model you use `torch.distributed.checkpoint`, which writes each piece and lets you restart even with a different number of GPUs.

### First a one-minute rehearsal

Do not start the real training at once. Run a hundred steps on two GPUs with few data and check three things: the loss is almost the same as on a single GPU with the same overall batch, all the cards work above 90%, the checkpoint saves **and loads back**. A one-minute rehearsal saves you from finding the problem after a night of machines running.

### The bill

What you pay is

$$
\text{cost} = \text{hours} \times \text{number of GPUs} \times \text{hourly price}
$$

With 8 GPUs going 5.7 times faster you spend $8 / 5.7 \approx 1.4$ times as much to finish earlier. Sometimes it is worth it, sometimes not: it depends on who is waiting.

**Spot** machines cost much less, but can be claimed back at any moment. They are fine only if you save a checkpoint often and know how to restart. SageMaker handles this part: with the *managed spot training* option it copies the checkpoints to S3 and restarts the job after an interruption. What is written **inside** the checkpoint, though, is up to you: it is the last step of the lesson on the training loop.

## Where it breaks

**All the GPUs see the same examples.** Without `DistributedSampler` each process reads the whole dataset. You pay for four GPUs to do the same thing four times.

**The same order at every epoch.** Forgetting `set_epoch` raises no error, just a slightly worse model. It is one of the most common oversights.

**Everything hangs, with no messages.** One process had an error or has one batch fewer, and the others wait forever for its gradients. Look at the logs of **every** rank, not only of zero.

**The metric comes from a single GPU.** Each evaluates its own slice of data. For the true number you must add up right answers and totals from all of them, then divide.

**Four processes write the same file.** The checkpoint gets corrupted. Only rank 0 writes, or you use distributed saving.

**You move to several machines at once.** Between two computers the network is much slower than between two GPUs in the same box. First fill one machine properly.

## Key terms

| Term | What it means |
|---|---|
| Activations | The intermediate results of the layers, kept for the backward pass |
| Gradient accumulation | Several backward passes on small groups, then a single step |
| Data parallel (DDP) | Same model on every GPU, different examples |
| All-reduce | The operation by which everyone gets the sum of everyone's values |
| Sharding | Splitting weights, gradients and Adam's state among the GPUs |
| FSDP, ZeRO | The names of sharding in PyTorch and in DeepSpeed |
| Activation checkpointing | Computing the activations again instead of keeping them |
| Rank | The number of each process, starting from zero |
| torchrun | The command that starts one process per GPU |
| Spot instance | A discounted machine that can be interrupted |

## Exercise: Splitting a batch without changing the result

- **`accumulate`** computes the gradient of a large batch one piece at a time. The last piece can be smaller: with 10 examples in groups of 4 you get 4, 4 and 2. A plain average of the three would give the last two too much weight. *Hint: multiply the loss of each piece by `len(xb) / len(x)` before the backward pass.*
- **`shard`** decides which examples each GPU sees in an epoch, like `DistributedSampler`. They all shuffle in the same way, with seed `seed + epoch`, then each takes one index every `workers`. If the numbers do not divide evenly, the first indices are repeated until everyone has the same amount, otherwise someone would wait forever. *Hint: `order[rank::workers]`.*
- **`ring_allreduce`** simulates the ring of the lesson: `n - 1` rounds to add up, `n - 1` to hand out the totals. Each worker sends a single piece per round, and only to its right neighbour. *Hint: prepare all the messages of the round **first** and deliver them afterwards, because in reality they leave together.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 54
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** How much memory do you need to train a model with 3 billion parameters with Adam at 32 bits? And on 4 GPUs with sharding? *Hint: $3 \cdot 16 = 48$ GB, then divided by 4. Activations not included.*
2. **The `/ 4` oversight.** Remove it in step 2 and compare the length of the two gradients. *Hint: `gradient(pieces).norm() / gradient(whole).norm()` must give 4.*
3. **A rebel copy.** In step 3 give the fourth copy different initial weights. After 20 steps does it get closer to the others? *Hint: it receives the same corrections, but from another starting point.*
4. **Where do you stop?** With `talk=0.02` compute speed and relative cost for 1, 2, 4, 8, 16 and 32 GPUs. How many would you use if twice the spending is the most you accept? *Hint: relative cost = GPUs divided by speed.*

**Done when**, given a model, a card and a deadline, you can say in five minutes whether it fits, which technique to use first, how many GPUs you need and roughly what it will cost.

## Check your understanding

**1. A model with 7 billion parameters weighs 28 GB at 32 bits. Why does training it take at least 112?**

- **A.** Because the training data are heavy
- **B.** Because you also need the gradients and the two averages Adam keeps for each weight
- **C.** Because PyTorch wastes memory

<details>
<summary>Answer</summary>

**B.** 28 for the weights, 28 for the gradients, 56 for Adam. And the intermediate results of the layers are still missing.

</details>

**2. Only 16 examples fit in memory, but you want to correct the weights as if they were 64. What do you do?**

- **A.** Four backward passes on groups of 16, then a single step
- **B.** Four steps with a lower learning rate
- **C.** You buy three GPUs

<details>
<summary>Answer</summary>

**A.** It is called gradient accumulation. The lesson shows the gradient is identical to that of the whole batch.

</details>

**3. Four GPUs with DistributedDataParallel. How much free memory do you gain on each?**

- **A.** Three quarters
- **B.** Half
- **C.** None: each GPU keeps a full copy of the model

<details>
<summary>Answer</summary>

**C.** DDP splits the examples, not the model. To split the model you need sharding, such as FSDP.

</details>

**4. You go from 4 to 8 GPUs and the speed does not change. What is the most likely cause?**

- **A.** The new GPUs are faulty
- **B.** The data arrive too slowly, so the GPUs wait
- **C.** The learning rate is wrong

<details>
<summary>Answer</summary>

**B.** The slowest part sets the pace. If it is data preparation, more GPUs only increase the bill.

</details>

**5. You have a model that fits in one GPU and a six-hour training run. What is the best choice?**

- **A.** Staying on one GPU and optimising that
- **B.** Using 64 GPUs
- **C.** Splitting the model with FSDP

<details>
<summary>Answer</summary>

**A.** More machines means more things that break. You move to several GPUs when memory or time force you to.

</details>

## Go deeper

- [PyTorch: Getting Started with Distributed Data Parallel](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [PyTorch: Getting Started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [AWS: Managed Spot Training in SageMaker AI](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html)

---

[← 53. Reading a paper and redoing its experiment](../53-reading-papers/README.md) &nbsp;·&nbsp; [55. Training a large model: budget, data, failures →](../55-large-model-training/README.md)
