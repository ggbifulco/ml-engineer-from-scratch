"""Training a large model: budget, data, failures

A training run that lasts weeks can only be tried once. You learn to predict its result with small runs, to clean the data of duplicates, to save at the right moment and to restart exactly where you were.
https://futureintelligence.space/academy/paths/ml-engineer/large-model-training
"""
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

slope, start = np.polyfit(np.log(work[1:4]), np.log(losses[1:4]), 1)        # a line, in logarithms
guess = np.exp(start + slope * np.log(work[4]))
print(f"every time the work grows 10 times the loss is multiplied by {10**slope:.2f}")
print(f"predicted for the largest: {guess:.3f}, measured: {losses[4]:.3f}")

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
