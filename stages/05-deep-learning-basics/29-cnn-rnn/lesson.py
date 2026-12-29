"""Convolutional and recurrent networks: images, signals, sequences

A dense network does not know that two pixels are neighbours, nor that yesterday comes before today. You build the two families that do, see where they work, where they forget, and when to choose them even today instead of a transformer.
https://futureintelligence.space/academy/paths/ml-engineer/cnn-rnn
"""
import numpy as np

def slide(signal, kernel):
    """Put the kernel on every position, multiply and add"""
    k = len(kernel); return np.array([signal[i:i + k] @ kernel for i in range(len(signal) - k + 1)])

heart = np.zeros(20); heart[[4, 11, 18]] = 1.0; heart += 0.1      # three beats on a flat line
print("change:", slide(heart, np.array([-1.0, 1.0])).round(1))
print("average:", slide(heart, np.ones(3) / 3).round(1))

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

torch.manual_seed(0); rng = np.random.default_rng(0)
digits, y = load_digits(return_X_y=True)                         # 1,797 digits, 8 by 8 pixels
canvas = np.zeros((len(digits), 1, 14, 14), np.float32)          # put on a larger sheet
canvas[:, 0, 3:11, 3:11] = digits.reshape(-1, 8, 8) / 16
X, y = torch.tensor(canvas), torch.tensor(y)
train, test = slice(0, 1200), slice(1200, None)

dense = nn.Sequential(nn.Flatten(), nn.Linear(196, 64), nn.ReLU(), nn.Linear(64, 10))
conv = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14 -> 7
                     nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                     nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(32, 10))
count = lambda net: sum(p.numel() for p in net.parameters())
print(f"weights: dense {count(dense):,}, convolutional {count(conv):,}")

def fit(net, x, y, steps=600, lr=3e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(steps):
        i = torch.randint(len(x), (64,)); loss = F.cross_entropy(net(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def right(net, x, y):
    with torch.no_grad(): return (net(x).argmax(1) == y).float().mean().item()

moved = torch.roll(X[test], (2, 2), (2, 3))                      # two pixels down and to the right
for name, net in (("dense", dense), ("convolutional", conv)):
    fit(net, X[train], y[train])
    print(f"{name:14} in place {right(net, X[test], y[test]):.0%}, "
          f"moved {right(net, moved, y[test]):.0%}")

def sees(layers):
    """How many input pixels one output looks at. layers: (kernel, stride)"""
    size, jump = 1, 1
    for k, s in layers: size += (k - 1) * jump; jump *= s
    return size

print("one 3x3:", sees([(3, 1)]), "| five 3x3:", sees([(3, 1)] * 5),
      "| five 3x3, halving each time:", sees([(3, 1), (2, 2)] * 5))

class RNN(nn.Module):
    """Reads one symbol at a time and keeps a note: the state"""
    def __init__(self, symbols, size):
        super().__init__(); self.new, self.old = nn.Linear(symbols, size), nn.Linear(size, size)

    def forward(self, x):                                        # x: (people, time, symbols)
        h = torch.zeros(len(x), self.old.out_features)
        for t in range(x.shape[1]): h = torch.tanh(self.new(x[:, t]) + self.old(h))
        return h

def influence(length, scale):
    """How much the first symbol still counts at the end: the gradient that reaches it"""
    torch.manual_seed(0); net = RNN(4, 32)
    with torch.no_grad(): net.old.weight.copy_(torch.linalg.qr(torch.randn(32, 32))[0] * scale)
    x = torch.randn(8, length, 4, requires_grad=True); net(x).pow(2).sum().backward()
    return (x.grad[:, 0].norm() / x.grad[:, -1].norm()).item()

for n in (5, 20, 80): print(f"{n:2} symbols: the first counts {influence(n, 1.0):.1e} of the last")

class GRU(nn.Module):
    """Two gates decide what to forget and how much to rewrite"""
    def __init__(self, symbols, size, start=-1.0):
        super().__init__(); self.gates = nn.Linear(symbols + size, 2 * size)
        self.note = nn.Linear(symbols + size, size); self.size = size
        nn.init.constant_(self.gates.bias, start)                # lower: rewrites less at first

    def forward(self, x):
        h = torch.zeros(len(x), self.size)
        for t in range(x.shape[1]):
            write, keep = torch.sigmoid(self.gates(torch.cat([x[:, t], h], 1))).chunk(2, 1)
            new = torch.tanh(self.note(torch.cat([x[:, t], keep * h], 1)))
            h = (1 - write) * h + write * new                    # a mix, not a replacement
        return h

def recall(n, length):
    """The first symbol is the answer, all the others are noise"""
    s = torch.randint(0, 4, (n, length)); return F.one_hot(s, 4).float(), s[:, 0]

def learn(cell, length, steps=400):
    torch.manual_seed(1); net = nn.Sequential(cell(4, 32), nn.Linear(32, 4))
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    for _ in range(steps):
        x, a = recall(64, length); loss = F.cross_entropy(net(x), a)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return right(net, *recall(1000, length))

cells = {"simple": RNN, "with gates": GRU, "with gates almost shut": lambda a, b: GRU(a, b, -3.0)}
for length in (5, 20, 40):
    print(f"{length:2} symbols:", {name: f"{learn(c, length):.0%}" for name, c in cells.items()})

class Causal(nn.Module):
    """A convolution over time that looks only backwards, with wider and wider steps"""
    def __init__(self, size=16, depth=4):
        super().__init__(); self.layers = nn.ModuleList(
            nn.Conv1d(1 if i == 0 else size, size, 2, dilation=2 ** i) for i in range(depth))
        self.out = nn.Linear(size, 1)

    def forward(self, x):                                        # x: (examples, time)
        h = x[:, None]
        for i, layer in enumerate(self.layers): h = torch.relu(layer(F.pad(h, (2 ** i, 0))))
        return self.out(h[:, :, -1])[:, 0]

t = np.arange(4000)
load = np.sin(t / 24 * 2 * np.pi) + 0.5 * np.sin(t / 168 * 2 * np.pi) + rng.normal(0, 0.15, 4000)
load = torch.tensor(load, dtype=torch.float32)                   # hours, with a day and a week
W = load.unfold(0, 17, 1); past, future = W[:, :16], W[:, 16]    # 16 hours to guess the next
net = Causal(); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(500):
    i = torch.randint(3000, (64,)); loss = F.mse_loss(net(past[i]), future[i])
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): e = (net(past[3200:]) - future[3200:]).abs().mean().item()
same = (past[3200:, -1] - future[3200:]).abs().mean().item()
print(f"mean error: network {e:.3f}, 'same as now' {same:.3f}, "
      f"noise that nobody can guess {0.15 * np.sqrt(2 / np.pi):.3f}")
