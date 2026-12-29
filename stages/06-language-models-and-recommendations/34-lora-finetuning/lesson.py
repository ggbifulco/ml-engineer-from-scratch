"""Fine-tuning with LoRA

Teaching a new behaviour to an already trained model, changing less than 1% of its numbers. You build LoRA from scratch, compare it with full fine-tuning and understand when you do not need it.
https://futureintelligence.space/academy/paths/ml-engineer/lora-finetuning
"""
def full(d_in, d_out): return d_in * d_out
def low_rank(d_in, d_out, r): return r * (d_in + d_out)

d = 4096
print(f"the whole matrix: {full(d, d):>11,} numbers")
for r in (4, 8, 16, 64):
    print(f"rank {r:2d}: {low_rank(d, d, r):>11,} numbers, {low_rank(d, d, r) / full(d, d):6.2%}")

import torch
torch.manual_seed(0)

B = torch.tensor([[1.], [2.], [0.], [-1.]])      # 4 rows, 1 column
A = torch.tensor([[3., 0., 1., 2.]])             # 1 row, 4 columns
print("8 numbers become 16:\n", B @ A)

def left_over(M, r):
    """How much of M is lost if we keep only its r most important directions."""
    U, S, V = torch.linalg.svd(M)
    return ((M - U[:, :r] * S[:r] @ V[:r]).norm() / M.norm()).item()

noise = torch.randn(64, 64)
simple = torch.randn(64, 3) @ torch.randn(3, 64) + 0.05 * noise     # 3 real directions, plus noise
for name, M in (("random matrix", noise), ("simple change", simple)):
    lost = " ".join(f"{left_over(M, r):4.0%}" for r in (1, 3, 8))
    print(f"{name}: lost with rank 1, 3, 8: {lost}")

import copy
from torch import nn

class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad = False          # frozen
        self.A = nn.Parameter(torch.randn(r, base.in_features) / r ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # zero: no effect at the start
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

def add_lora(model, r=4):
    model = copy.deepcopy(model)
    for i, layer in enumerate(model):
        if isinstance(layer, nn.Linear): model[i] = LoRALinear(layer, r)
    return model

def network():
    return nn.Sequential(nn.Linear(16, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                         nn.Linear(128, 1))

base = network()
lora = add_lora(base)
x = torch.randn(5, 16)
count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
print("same answers before training:", torch.allclose(base(x), lora(x)))
print(f"numbers to train: {count(base):,} -> {count(lora):,}")

def fit(model, X, y, steps=1500, lr=3e-3):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

def error(model, X, y):
    with torch.no_grad(): return nn.functional.mse_loss(model(X), y).item()

w = torch.randn(16, 1); w = 1.5 * w / w.norm()
old_task = lambda X: torch.sin(X @ w)
new_task = lambda X: torch.sin(X @ w + 0.8 * X[:, :1])               # similar, but shifted
X_big, X_small, X_test = torch.randn(4000, 16), torch.randn(150, 16), torch.randn(2000, 16)

fit(base, X_big, old_task(X_big))                                    # a lot of data, once
scratch = fit(network(), X_small, new_task(X_small), 400)
tuned = fit(copy.deepcopy(base), X_small, new_task(X_small), 400)
lora  = fit(add_lora(base), X_small, new_task(X_small), 400)
print("error on 2,000 unseen examples        new task   old task   trained numbers")
for name, m in (("base, untouched", base), ("new network, 150 examples", scratch),
                ("full fine-tuning, 150 examples", tuned), ("LoRA, 150 examples", lora)):
    new, old = error(m, X_test, new_task(X_test)), error(m, X_test, old_task(X_test))
    print(f"{name:36s} {new:8.3f}   {old:8.3f}   {count(m) if m is not base else 0:8,}")

def merge(model):
    """Add the correction to the weights: same answers, no extra work at each call."""
    out = copy.deepcopy(model)
    for i, layer in enumerate(out):
        if isinstance(layer, LoRALinear):
            layer.base.weight.data += layer.scale * layer.B.data @ layer.A.data
            out[i] = layer.base
    return out

merged = merge(lora)
with torch.no_grad():
    print("largest difference after merging:", f"{(merged(X_test) - lora(X_test)).abs().max():.6f}")
    for layer in lora:
        if isinstance(layer, LoRALinear): layer.scale = 0            # switch the adapter off
    print("adapter off = original model:   ", torch.equal(lora(X_test), base(X_test)))

IGNORE = -100                                    # the value that PyTorch's loss skips
prompt = ["<user>", "Where", "is", "8812", "?", "<assistant>"]
answer = ["Shipped", "on", "3", "May", "<end>"]
tokens = prompt + answer
labels = [IGNORE] * len(prompt) + answer
print("token      ", " ".join(f"{t:>11s}" for t in tokens[4:]))
print("to predict ", " ".join(f"{'-' if t == IGNORE else t:>11s}" for t in labels[4:]))

scores = torch.zeros(4, 10); scores[0, 1] = scores[1, 2] = 5.0       # right on 2 tokens out of 4
target = torch.tensor([IGNORE, IGNORE, 3, 4])                        # the first two are the prompt
everything = torch.tensor([1, 2, 3, 4])
for name, goal in (("everything", everything), ("the answer", target)):
    print(f"loss on {name}: {nn.functional.cross_entropy(scores, goal):.2f}")

def gigabytes(numbers, bits): return numbers * bits / 8 / 1e9

model, rank, layers, wide = 8e9, 16, 32, 4096    # an 8-billion model, LoRA on 4 matrices per layer
adapter = layers * 4 * low_rank(wide, wide, rank)
print(f"adapter: {adapter / 1e6:.1f} million numbers, {adapter / model:.2%} of the model, "
      f"{gigabytes(adapter, 16) * 1000:.0f} MB")
rows = {"full fine-tuning": gigabytes(model, 16) + gigabytes(model, 16) + gigabytes(2 * model, 32),
        "LoRA":             gigabytes(model, 16) + gigabytes(adapter, 32) * 4,
        "QLoRA (4 bit)":    gigabytes(model, 4) + gigabytes(adapter, 32) * 4}
for name, gb in rows.items(): print(f"{name:17s} about {gb:5.1f} GB, plus the activations")
