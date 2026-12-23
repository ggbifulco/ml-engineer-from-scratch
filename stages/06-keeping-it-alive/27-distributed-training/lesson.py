"""Training on several GPUs

Data parallelism, gradient accumulation and when it is worth it.
https://futureintelligence.space/academy/paths/ml-engineer/distributed-training
"""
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
