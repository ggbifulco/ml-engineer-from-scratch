[ML Engineer from scratch](../../../README.md) / [Towards a senior role](../README.md)

# Training a large model: budget, data, failures

A training run that lasts weeks can only be tried once. You learn to predict its result with small runs, to clean the data of duplicates, to save at the right moment and to restart exactly where you were.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/11-towards-a-senior-role/55-large-model-training/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/large-model-training)

## Why you need it

Your team wants a model specialised in legal documents. The quote says: 256 GPUs for five days, more than 80,000 euros. You start tomorrow.

Whoever is paying will ask you three questions.

1. **How good will it be?** With a small model you try, look, try again. Here you cannot: the second attempt costs another 80,000 euros.
2. **With which data?** If one page in three is a copy, a third of the money goes into rereading.
3. **And if it breaks?** While training Llama 3, on more than 16,000 GPUs, Meta counted 419 unexpected interruptions in 54 days. One every three hours.

The lesson on distributed training explained how to *split* the work among cards. This one explains how to **plan it and bring it to the end**. These skills are useful on a small scale too: whoever launches a two-day fine-tuning and loses it at the fortieth hour has the same problem.

An honest warning: here you will not train a large model. You will build each piece in miniature, on your computer, where you can see whether it works.

## How it works

### The count of operations

For each token, each parameter does one multiplication and one addition on the way forward: two operations. On the way back, to compute the gradients, the work is about double. In all

$$\text{operations} \approx 6 \cdot N \cdot D$$

where $N$ is the number of parameters and $D$ the number of training tokens. Divide by how many operations per second a card **really** does, which is often 30-50% of what is written on the box, and you get the hours. (In Mixture of Experts models only the parameters used for each token count.)

### The loss follows a law

If you grow model, data and computing together, the loss goes down in a surprisingly regular way:

$$L(C) \approx a \cdot C^{-b}$$

In words: every time the computing $C$ is multiplied by ten, the loss is multiplied by the same number, a little below 1. In a chart with logarithmic scales it is a **straight line**, and a line can be extended. This is the **scaling law**.

![Predicting the large run](figures/ladder.en.svg)

*Five real training runs, which you will do in step 2. The line uses three small runs and guesses the fifth.*

### A bigger model or more data?

With the same budget you can choose: many parameters and few tokens, or the opposite. The *Chinchilla* study of 2022 proposed this form:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

$E$ is the floor: the uncertainty of language, which no model removes. The second term is the price of a small model, the third that of little data.

![The same budget spent in different ways](figures/balance.en.svg)

*The bottom of the valley is wide: being wrong by a factor of two costs little. Being wrong by ten costs a lot.*

Careful: it is the best point for those who pay only for **training**. If the model will be used by millions of people, it pays to make it smaller and train it for much longer, because afterwards each answer costs less. This is why today's models often see hundreds or thousands of tokens per parameter.

### Data goes through four filters

![The data filters](figures/funnel.en.svg)

*Language and quality, copies, test. In every project the proportions differ: measure them.*

Identical copies are found by comparing a fingerprint of the text. **Almost** identical ones, such as the same news story picked up by a hundred sites, are harder. You split each page into groups of five words and measure how many they have in common:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

that is, shared groups divided by total groups. But with a billion pages you cannot compare all the pairs. You need a shortcut, **MinHash**, which you will build in step 4.

### Saving without waste

A **checkpoint** is a complete photograph of the training. When something breaks you restart from the last one, and the work done after it is lost.

![Crash and restart](figures/timeline.en.svg)

If saving takes a time $C$ and failures arrive on average every $M$, the best interval is about

$$T = \sqrt{2 \, C \, M}$$

It is the formula of Young and Daly, born in the 1970s for other computers. It holds when $C$ is much smaller than $M$.

## Build it

### Step 1: the quote

The price, the speed of the card and the share used are assumptions of ours: replace them with yours. They do not include attempts, mistakes, disks and people.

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

From "small" to "large" the cost goes from 500 euros to 11 million. The model with 70 billion parameters trains in three weeks only if you find 8,192 cards that never stop.

### Step 2: the ladder

We train five bigger and bigger networks to guess the next character. The text is the code of Python's standard library, which you already have on your disk. Each rung uses about four times the computing of the one before.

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

Now the prediction. We use runs two, three and four to draw the line, and we **do not look** at the fifth.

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

Predicted 1.628, measured 1.643. This is what you do before spending: a ladder of attempts that cost 1%, 5%, 20%. If the next rung does not land where it should, there is a mistake to find **now**.

Two cautions. The first run was off the line: models that are too small prove nothing. And a line cannot go down forever, because sooner or later the floor $E$ makes itself felt.

### Step 3: splitting the budget

How many parameters, given the budget? We use the Chinchilla formula with two sets of numbers: those published in 2022 and those obtained in 2024 by other researchers, starting from the same experiments.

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

With the same data, on a large budget, one set of numbers says 122 tokens per parameter and the other 17. The second agrees with the rule everybody quotes: **about 20 tokens per parameter**. The reason is instructive: according to the 2024 re-reading, the published numbers did not describe the points well.

The practical lesson: do not copy other people's constants to decide on an expense. Different data, tokeniser and architecture give different curves. Copy the **method**, and measure your own.

### Step 4: finding the copies

MinHash works like this. Shuffle all the possible groups of words and, for each page, keep the one that comes first. The probability that two pages keep **the same one** is exactly their similarity $J$. Repeating with 64 shuffles, the share of equal results is an estimate. This way every page, long or short, becomes 64 numbers.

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

A single word changed, `twelve` into `fourteen`, and the true similarity already drops to 69%: each word is in five groups. The estimate says 61%.

`twins` avoids comparing everything with everything. It splits the 64 numbers into 16 bands of 4 and puts pages with an identical band in the same drawer. Only those are really compared.

![The probability of meeting](figures/scurve.en.svg)

*Changing the number of bands moves the threshold. Here it is around 50%.*

The same tool serves for the fourth filter: searching the training data for the questions of the benchmarks you will measure the model with.

### Step 5: restarting from exactly there

We stop the training at step 400 and do three more, in four ways: without stopping, with the whole state, without the position in the data, without the optimiser.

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

With the complete state the result is **identical to the last digit**. It is the test to run on every checkpoint system: if the numbers match, nothing is missing.

Without the optimiser the loss gets worse at once. Without the position in the data here it is even a little lower, by chance, and this is what makes it dangerous: no chart warns you that the model is rereading the first pages and will never see the last ones.

### Step 6: how often to save

We simulate 40 days of work with a failure every 3.1 hours on average, as in the case of Llama 3. Let us suppose 2 minutes to save and 15 to restart.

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

![The valley of intervals](figures/valley.en.svg)

*The formula, which is written in one line, finds the maximum of the simulation.*

Even doing everything right, a fifth of the time is lost. To improve, changing the interval is not enough: you must lower the two costs. If saving happens in the background, $C$ drops to a few seconds. If the broken machine is replaced automatically, restarting takes two minutes. Meta reports having gone above 90% of useful time.

### Step 7: a guard for broken batches

A corrupted file enters the training for 30 steps. A guard compares the size of the gradient with the usual one: if it is more than four times as large, it skips the step.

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

Without a guard the loss rises from 2.30 to 2.80. Then it recovers, but the steps to get back are paid for. With the guard you hardly notice.

The guard, however, **must make noise**. If it skips one step in ten thousand it is a broken file. If it skips one in ten, you have a real problem and it is hiding it.

Run it: `python learn.py run 55`.

## In production

### The checkpoint with PyTorch

With a model split among many cards, each saves its own piece. `async_save` copies the state in memory and writes to disk while the training goes on.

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

The `.metadata` file is written last: if it is missing, that checkpoint is half done and must be ignored. The `loader` must be able to say where it has got to. With many GPUs the random state must be saved for each one.

The program is launched so that it restarts by itself:

```bash
torchrun --nnodes=32 --nproc-per-node=8 --max-restarts=20 \
  --rdzv-backend=c10d --rdzv-endpoint=$HEAD:29500 train.py
```

### Before spending

| Check | When it is fine |
|---|---|
| Overfitting on a single batch | The loss goes almost to zero |
| Restart | Identical loss with and without the interruption |
| Ladder of runs | The last rung lands within 2% of the prediction |
| One-hour trial with all the cards | The speed is the one in the quote |
| Provoked failure | You kill a process: it restarts without anyone stepping in |
| Copies and test | No benchmark question in the training data |

The provoked failure is the one everybody skips. A recovery system that has never been tried is not a recovery system.

### Finding the learning rate

A learning rate that is good for the small model may be too high for the large one. There are two roads: look for it at every rung of the ladder and extend that trend too, or use a parametrisation, called **muP**, designed precisely so that the best value stays the same as the network gets wider.

### During the run

Watch a few curves, always the same ones: training loss and loss on separate data, size of the gradient, tokens per second, hours since the last checkpoint, steps skipped. Keep a **diary**: every restart and every change, with date and reason. After a month nobody remembers why the learning rate changed at step 41,000.

Decide beforehand **who can stop everything** and by which criterion, for example: loss 5% above the prediction for 2,000 steps. At three in the morning there is no debating.

### And if you do not need it?

Training from scratch is almost always the wrong choice. First come a better prompt, RAG, fine-tuning, and then *continued pretraining*, that is, making an already trained open model read your documents. It makes sense to start from scratch if the data is of another kind, such as proteins, signals or a missing language, or for legal reasons.

## Where it breaks

- **Extending the line too far.** Three points close together say nothing about a run a thousand times larger. Move forward by 4-10 times at a time.
- **Confusing the loss with usefulness.** The loss is easy to predict. The ability to do a certain task much less so: measure it at every rung.
- **Filtering too much.** A quality filter trained on Wikipedia throws away dialects, forums, code. Read a hundred rejected pages at random.
- **Checkpoints that fill the disk.** A 70 billion model with its optimiser weighs close to a terabyte. Keep the last three and one every so often.
- **A checkpoint never read again.** Files written and corrupted, discovered on the day of the failure. Reload one every day.
- **A slow card.** They all wait for the slowest. Record the time for each machine, not only the average.
- **Silent errors.** A faulty GPU can get the sums wrong without stopping. If the loss moves strangely, repeat the same step on another machine.
- **Changing three things at once** halfway through. If it improves, you do not know why. If it gets worse, you do not either.

## Key terms

| Term | What it means |
|---|---|
| FLOP | One operation between numbers with a decimal point |
| Scaling law | The rule by which the loss goes down as resources grow |
| Compute-optimal | The best split between parameters and data for a training budget |
| Pretraining | The first training, on enormous amounts of text |
| Deduplication | Removing equal or almost equal pages |
| MinHash | A short fingerprint that lets you estimate how similar two texts are |
| Contamination | Test questions that ended up in the training data |
| Checkpoint | A complete photograph to restart from |
| MTBF | The mean time between two failures |
| Goodput | The part of the time that produces useful work |
| muP | A parametrisation that keeps the learning rate valid when the width changes |

## Exercise: Quote, copies and checkpoints

Write the tools you need before and during an expensive training.

- **`quote`** estimates card-hours and days. *Hint: 6 operations per parameter and per token; divide by the speed really used.*
- **`predict`** draws the line in the logarithms and extends it. *Hint: `np.polyfit` on logarithms, then `np.exp`.*
- **`jaccard`** measures the similarity between two texts by groups of words.
- **`drop_copies`** keeps only the pages that resemble none already kept. *Hint: go in order and compare with those kept.*
- **`best_interval`** applies the formula of Young and Daly and chooses a whole number of steps, at least 1.
- **`last_complete`** finds the checkpoint to restart from, ignoring those half written.
- **`Resumable`** is a data loader that shuffles the examples and restarts from the exact point. *Hint: the order must depend only on seed and epoch, so saving two numbers is enough.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 55
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **One more rung.** Add a run four times bigger to step 2. First write the prediction, then launch it. *Hint: width 512, 4,800 steps. Redo the line with the last three points.*
2. **Your copies.** Apply `signature` and `twins` to the files of a real folder. *Hint: for short text files reduce `k` to 3 and check by hand ten of the pairs found.*
3. **Saving in the background.** In step 6 bring saving down to 5 seconds and restarting to 2 minutes. Which interval does the formula suggest? How much useful time do you get? *Hint: watch the units, the function wants hours.*
4. **The real failure.** Take one of your training runs, kill it halfway with `kill -9` and restart it. *Hint: compare the loss at the final step with that of a run that was never interrupted and is equal in everything else.*

**Done when** you have a quote with its assumptions written down, a prediction confirmed by a larger run, a restart identical to the last digit, a reasoned saving interval, and a written rule for stopping everything.

## Check your understanding

**1. You have to train a model that costs 80,000 euros. What do you do first?**

- **A.** You launch it and watch the loss
- **B.** You launch bigger and bigger runs and check that each one predicted the next
- **C.** You buy more GPUs

<details>
<summary>Answer</summary>

**B.** If the loss follows a straight line on a logarithmic scale, the large run has an expected result. If it does not land there, there is a mistake.

</details>

**2. What does the formula 6 × parameters × tokens tell you?**

- **A.** The memory needed
- **B.** Roughly how many operations the training needs
- **C.** The final loss

<details>
<summary>Answer</summary>

**B.** Two operations per parameter and per token on the way forward, four on the way back. Divided by the real speed of the cards it gives the hours.

</details>

**3. You restart from a checkpoint that contains only the weights. What have you lost?**

- **A.** Nothing: the weights are the model
- **B.** The optimiser's state and the position in the data
- **C.** Only the configuration

<details>
<summary>Answer</summary>

**B.** Adam starts again without memory and the data starts from the beginning: some examples are seen twice, others never.

</details>

**4. Saving takes 2 minutes and something breaks every 3 hours. How often do you save?**

- **A.** Every 5 minutes, to be safe
- **B.** Every 3 hours, as long as it lasts on average
- **C.** About every half hour

<details>
<summary>Answer</summary>

**C.** The square root of 2 × 2 × 185 minutes is 27. More often you waste time saving, less often redoing lost work.

</details>

**5. Why remove almost identical pages from the training data?**

- **A.** To take up less disk
- **B.** The model learns their text by heart and you pay to reread the same thing
- **C.** Because they slow down the tokeniser

<details>
<summary>Answer</summary>

**B.** And if a duplicate ends up in the test, you measure memory, not skill.

</details>

## Go deeper

- [Training compute-optimal large language models (Chinchilla)](https://arxiv.org/abs/2203.15556)
- [Chinchilla scaling: a replication attempt](https://arxiv.org/abs/2404.10102)
- [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783)
- [PyTorch: asynchronous saving with distributed checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

---

[← 54. Distributed training: when one GPU is not enough](../54-distributed-training/README.md) &nbsp;·&nbsp; [56. Profiling: where time and memory go, on CPU and GPU →](../56-profiling-performance/README.md)
