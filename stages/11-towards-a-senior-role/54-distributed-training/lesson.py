"""Distributed training: when one GPU is not enough

The model does not fit in memory, or training takes a month. You find out where the gigabytes go, how work is split among several GPUs and why twice the cards do not make you twice as fast.
https://futureintelligence.space/academy/paths/ml-engineer/distributed-training
"""
import copy
import torch
from torch import nn

def memory_gb(billions, bytes_each):                       # one billion bytes is one GB
    return billions * bytes_each

print("parameters  weights  gradients    Adam   total")
for name, b in (("100 M", 0.1), ("1 B", 1), ("7 B", 7), ("70 B", 70)):
    weights, grads, adam = memory_gb(b, 4), memory_gb(b, 4), memory_gb(b, 8)   # 32-bit numbers
    print(f"{name:10s} {weights:7.1f} {grads:10.1f} {adam:7.1f} {weights + grads + adam:7.1f} GB")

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

def step_time(gpus, work=1.0, talk=0.05, data=0.0):        # seconds, for the same total batch
    return max(work / gpus + (talk if gpus > 1 else 0), data)

print("GPUs   ideal   real   slow data")
for n in (1, 2, 4, 8, 16, 64):
    real, slow = step_time(1) / step_time(n), step_time(1, data=0.3) / step_time(n, data=0.3)
    print(f"{n:4d} {n:6d}x {real:5.1f}x {slow:8.1f}x")

def per_gpu(billions, gpus, sharded):                      # weights, gradients and Adam
    return billions * 16 / (gpus if sharded else 1)

for gpus in (1, 4, 8):
    print(f"7 B on {gpus} GPUs: copies {per_gpu(7, gpus, False):5.0f} GB each, "
          f"divided {per_gpu(7, gpus, True):5.0f} GB each")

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
