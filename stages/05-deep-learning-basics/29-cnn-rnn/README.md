[ML Engineer from scratch](../../../README.md) / [Deep learning basics](../README.md)

# Convolutional and recurrent networks: images, signals, sequences

A dense network does not know that two pixels are neighbours, nor that yesterday comes before today. You build the two families that do, see where they work, where they forget, and when to choose them even today instead of a transformer.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/29-cnn-rnn/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/cnn-rnn)

## Why you need it

An electrocardiogram is a row of numbers, one every few thousandths of a second. A cardiologist looks for a precise shape: a narrow spike followed by a wide wave. They do not care whether it arrives at second 2 or at second 7.

A dense network, the one you have built so far, cannot reason like this. It has one weight for value number 200 and another, completely independent, for value number 201. If during training the spike always fell at second 2, at second 7 it will not recognise it. It would have to learn the same shape from scratch for every position.

A lot of data has a structure of this kind: images, audio, sensors, texts, prices. **Neighbours matter**, and often **order** matters too. Two families of networks were born to exploit it:

- **convolutional** networks (CNNs) look for the same pattern in every position;
- **recurrent** networks (RNNs) read one element at a time and keep a note.

Today transformers are used for text. These two families, though, are everywhere in phones, factories, hospitals, and many ideas of recent models come from here. And interviews still ask about them.

## How it works

### Convolution: a lens that slides

Take a handful of numbers, the **kernel**. Place it on the beginning of the signal, multiply each number by the one underneath, add up. Then move by one and repeat.

![A kernel that slides](figures/sliding.en.svg)

*The kernel [-1, 1] computes "this one minus the previous": it is green where the signal rises, red where it falls.*

For a signal $x$ and a kernel $k$ of length 3, the result in position $i$ is

$$y_i = k_1 x_i + k_2 x_{i+1} + k_3 x_{i+2}$$

It is a dot product, repeated in every position with **the same weights**. You do not choose the numbers of the kernel: the network learns them. A layer has many kernels, and each produces a **channel**, that is, a map of where it found its pattern.

With images it is the same: the kernel is a small square, for example 3×3, that slides horizontally and vertically.

### Seeing far away

A kernel of 3 sees three values. But a second layer looks at three results of the first, and each of them had seen three.

![The receptive field](figures/field.en.svg)

*The area of the input that influences an output is called the receptive field.*

To widen it quickly you halve the size between one layer and the next, keeping the largest value of each small group. It is called **pooling**. This way the first layers find edges, those in the middle shapes, the last ones objects.

### Recurrence: a note passed forward

A recurrent network reads one element at a time. At each step it combines what it sees, $x_t$, with the **state** $h_{t-1}$, a vector that sums up everything it has read before:

$$h_t = \tanh(W x_t + U h_{t-1})$$

![A recurrent network, unrolled](figures/unrolled.en.svg)

*They are not five networks: it is the same one, used five times. So it works with sequences of any length.*

### The memory problem

To get to the end, the information about the first word goes through $U$ and the hyperbolic tangent at every step. Each time it shrinks a little. If 80% of it is left at every step, after 80 steps what remains is

$$0.8^{80} \approx 0.00000002$$

And since the gradient travels the same road backwards, the network **cannot even learn** that the first word was important.

### Gates

The solution is not to rewrite everything. A **gate** is a number between 0 and 1, computed by the network itself, that says how much of the note must change:

$$h_t = (1 - z_t) \cdot h_{t-1} + z_t \cdot \tilde{h}_t$$

Here $\tilde{h}_t$ is the proposed new note and $z_t$ is the gate. With $z_t$ close to zero the old state goes through almost intact. The simplest version is called **GRU**, the most famous one **LSTM**, which also keeps a memory separate from the state.

## Build it

### Step 1: two kernels on the same signal

A simplified heartbeat: three peaks on a flat line. One kernel measures changes, the other averages three values.

```python
import numpy as np

def slide(signal, kernel):
    """Put the kernel on every position, multiply and add"""
    k = len(kernel); return np.array([signal[i:i + k] @ kernel for i in range(len(signal) - k + 1)])

heart = np.zeros(20); heart[[4, 11, 18]] = 1.0; heart += 0.1      # three beats on a flat line
print("change:", slide(heart, np.array([-1.0, 1.0])).round(1))
print("average:", slide(heart, np.ones(3) / 3).round(1))
```
```text
change: [ 0.  0.  0.  1. -1.  0.  0.  0.  0.  0.  1. -1.  0.  0.  0.  0.  0.  1.
 -1.]
average: [0.1 0.1 0.4 0.4 0.4 0.1 0.1 0.1 0.1 0.4 0.4 0.4 0.1 0.1 0.1 0.1 0.4 0.4]
```

The first result is 1 where each beat begins, wherever it is, and ignores the baseline. The second smooths: it is the simplest way to remove noise. Two different sets of numbers, two different jobs.

### Step 2: two networks for the same digits

The handwritten digits in scikit-learn are small squares of 8×8 pixels. We put them in the centre of a 14×14 sheet, then prepare a dense network and a convolutional one.

```python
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
```
```text
weights: dense 13,258, convolutional 5,130
```

The convolutional one has fewer than half as many parameters. The last piece, `AdaptiveMaxPool2d(1)`, asks each channel: *did you find your pattern, somewhere?* The position is forgotten on purpose.

### Step 3: moving the digits

We train both on centred digits. Then we try them on digits in their place and on digits moved by two pixels.

```python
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
```
```text
dense          in place 92%, moved 2%
convolutional  in place 95%, moved 86%
```

![The moving test](figures/shift.en.svg)

*Two pixels. A person would not even notice.*

The dense one drops to 2%: worse than guessing at random, which would give 10%. The convolutional one stays at 86%. It is not perfect, because the pooling and the borders of the sheet still leave some trace of the position.

The difference does not come from more data or more computing. It comes from an **assumption put into the architecture**: the same pattern can appear anywhere. It is called an *inductive bias*. If the assumption is true, you save a great many examples. If it is false, for example in a table where the columns are age, income and city, convolution makes no sense.

### Step 4: how much does it see?

`sees` computes the receptive field of a stack of layers. Each layer adds the width of its kernel, multiplied by the jumps made before.

```python
def sees(layers):
    """How many input pixels one output looks at. layers: (kernel, stride)"""
    size, jump = 1, 1
    for k, s in layers: size += (k - 1) * jump; jump *= s
    return size

print("one 3x3:", sees([(3, 1)]), "| five 3x3:", sees([(3, 1)] * 5),
      "| five 3x3, halving each time:", sees([(3, 1), (2, 2)] * 5))
```
```text
one 3x3: 3 | five 3x3: 11 | five 3x3, halving each time: 94
```

Five layers see 11 pixels. Halving every time they see 94. If the object to recognise is 200 pixels wide and the network sees 11, no training will save it: it is the first sum to do when a CNN does not learn.

### Step 5: the memory that fades

We build the simple recurrent network. Then we measure how much the final result depends on the first symbol and how much on the last, by looking at the gradients.

```python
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
```
```text
 5 symbols: the first counts 1.5e-01 of the last
20 symbols: the first counts 2.0e-03 of the last
80 symbols: the first counts 4.7e-12 of the last
```

With 5 symbols the first counts one seventh of the last. With 80 it counts 0.000000000005: for the network it never existed.

### Step 6: remembering the first symbol

A cruel game: you see a sequence of random symbols and at the end you must say which was the **first**. Guessing at random you are right 25% of the time. We try the simple network and a GRU in two versions: the second starts with its gates almost shut, that is, at first it rewrites very little.

```python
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
```
```text
 5 symbols: {'simple': '100%', 'with gates': '100%', 'with gates almost shut': '100%'}
20 symbols: {'simple': '25%', 'with gates': '100%', 'with gates almost shut': '100%'}
40 symbols: {'simple': '25%', 'with gates': '26%', 'with gates almost shut': '100%'}
```

![How fast memory fades](figures/fading.en.svg)

*Measured before training. "1e-4" means one ten-thousandth.*

The simple one stops before 20 symbols. The gates get to 20. At 40 only the version that starts almost shut works.

The lesson is subtler than "gates solve the problem". Gates give the **possibility** of remembering. But if at the start they rewrite a quarter of the note at every step, the gradient fades anyway before the network finds out that remembering pays. The starting value of a parameter decides what can be learned.

### Step 7: a convolution over time

There is a way of reading a sequence without recurrence: a convolution that looks **only backwards**, with wider and wider steps. It is called *causal* and *dilated*.

```python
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
```
```text
mean error: network 0.144, 'same as now' 0.225, noise that nobody can guess 0.120
```

![A dilated convolution](figures/dilated.en.svg)

*Each layer doubles the distance. With four layers you see 16 moments, with ten more than a thousand.*

The signal imitates electricity use: a daily rhythm, a weekly one, some noise. The network is off by 0.144. "The next is the same as now", the most trivial rule, by 0.225. And the noise alone is worth 0.120, so no model in the world could go below it. **Knowing this floor** avoids weeks of useless attempts.

Unlike an RNN, here all the moments are computed in parallel, and on a GPU the difference in speed is enormous.

Run it: `python learn.py run 29`.

## In production

### With PyTorch

You do not need to write the loops by hand. The ready-made layers are much faster, because they run in compiled code.

```python
import torch
import torch.nn as nn

class Sensors(nn.Module):
    """Classifies recordings: a few convolutions shorten the signal, then a recurrent layer reads it"""
    def __init__(self, channels, classes, size=64):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(channels, size, 7, stride=2, padding=3), nn.BatchNorm1d(size), nn.ReLU(),
            nn.Conv1d(size, size, 5, stride=2, padding=2), nn.BatchNorm1d(size), nn.ReLU())
        self.rnn = nn.GRU(size, size, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * size, classes)

    def forward(self, x):                              # (examples, channels, time)
        h, _ = self.rnn(self.front(x).transpose(1, 2)) # (examples, time / 4, 2 * size)
        return self.out(h.mean(1))

net = Sensors(channels=6, classes=5)
print(net(torch.randn(8, 6, 500)).shape)               # torch.Size([8, 5])
```

`bidirectional=True` reads the sequence in both directions. It is perfectly fine for classifying a finished recording, it is **forbidden** for predicting the future or working in real time: it would use data that does not exist yet.

For images almost nobody starts from zero: you take a network already trained, such as a ConvNeXt or a ResNet, and replace its last layer.

### What to choose today

| Situation | Try first | Why |
|---|---|---|
| Images, little data | An already trained CNN | The right assumption is inside the architecture |
| Images, huge amounts of data | A vision transformer or a modern CNN | They are equivalent: speed and tools decide |
| Text | A transformer | Enormous models already available |
| Sensors, audio, short signals | A 1D CNN | Small, fast, parallel |
| One value at a time, on a microcontroller | A GRU | A small state, no window to keep |
| Tables | Gradient boosting | Columns have no neighbours |
| Time series of sales | A seasonal baseline, then boosting | It is often enough, and easier to explain |

### The idea that came back

Recurrent networks have an advantage transformers do not: for each new word they always do the same amount of work, while attention must look at the whole past again. In recent years models with a state have returned, such as Mamba, which can be trained in parallel. Some language models today alternate layers of this kind with attention layers. Gates are everywhere: in the feed-forward networks of transformers, in Mixture of Experts, in some forms of attention.

### Training a recurrent network

- **Clip the gradient** (`clip_grad_norm_`): besides vanishing it can explode, and one batch is enough.
- **Sequences of different lengths**: fill the shorter ones and tell the network where they end (`pack_padded_sequence`), otherwise the last state sums up the filling.
- **Very long sequences**: split them, pass the state from one piece to the next, but detach the gradient with `detach()`.
- **Normalise** each sensor with the mean and deviation computed on the training data.

## Where it breaks

- **Peeking into the future.** A convolution with `padding="same"` centres the window and looks ahead too. In a forecast it is an invisible mistake: splendid results in testing, useless live.
- **Mixing up the dimensions.** `Conv1d` wants (examples, channels, time), `GRU` with `batch_first` wants (examples, time, channels). If you swap them, the code often runs anyway.
- **A receptive field that is too small.** The network cannot see the pattern, but the loss still goes down a little, and it just looks like a mediocre model.
- **Mixing pieces of the same recording** between training and test. Neighbouring windows are almost copies. You split by patient, by machine, by day.
- **Believing that a CNN withstands everything.** It withstands moves, not rotations or changes of scale. For those you need examples, also created with data augmentation.
- **Using the previous user's state.** In production the state must be reset between one sequence and the next, otherwise one person's predictions depend on another's.

## Key terms

| Term | What it means |
|---|---|
| Kernel | A small group of weights that slides over the whole input |
| Channel | The map produced by one kernel |
| Weight sharing | The same numbers used in every position |
| Receptive field | The part of the input that influences an output |
| Pooling | Summing up a group of values in a single one |
| Inductive bias | An assumption about the data put into the architecture |
| Hidden state | The note a recurrent network carries with it |
| Vanishing gradient | The signal that shrinks step by step until it disappears |
| Gate | A number between 0 and 1 that decides how much to let through |
| GRU, LSTM | Recurrent networks with gates |
| Causal convolution | It looks only at the present and the past |
| Dilation | Leaving gaps in the kernel to see further |

## Exercise: Causal convolutions and gates, by hand

Write with NumPy the bricks of the networks that read sequences.

- **`conv1d`** slides a kernel over a signal with several channels, with jumps (`stride`) and gaps (`dilation`). *Hint: for each position take the columns `i, i + d, i + 2d...`, multiply and add everything up.*
- **`causal`** adds the right zeros in front, so that the output has the same length as the input and never looks ahead. *Hint: you need `(k - 1) * dilation` zeros, only on the left.*
- **`receptive_field`** computes how many moments a stack of layers sees.
- **`params`** counts the parameters of a convolutional layer and of a dense one that produce the same output.
- **`gru_step`** computes one step of a GRU with its gates. *Hint: follow the formulas in the description, in order.*
- **`half_life`** says after how many steps half of the memory is left, if the gate always rewrites the share `z`.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 29
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Teaching the moves.** Train the dense network on digits moved at random by 0-3 pixels. How much does it improve? How many examples does it take to reach the convolutional one? *Hint: apply `torch.roll` with a different move for each batch.*
2. **Further away.** In step 6 get to 100 symbols with the GRU. *Hint: lower the starting value of the gates further, then try a shorter sequence at first and lengthen it bit by bit.*
3. **Sixteen or one hundred and sixty-eight?** In step 7 the network sees 16 hours. Make it see a whole week and look at whether it gets closer to 0.120. *Hint: with kernels of 2 you need 8 layers, which see 256 hours. Lengthen `unfold` too.*
4. **A real signal.** Download a dataset of accelerometers, such as UCI's "Human Activity Recognition", and recognise whether a person is walking, climbing stairs or sitting. *Hint: split by person, not by window.*

**Done when** you have a 1D CNN and a GRU on the same real signal, with a test split by person or machine, you can say how much of the past each one sees, you compare them with a trivial rule, and you can explain which you would put on a battery-powered device.

## Check your understanding

**1. A dense network recognises 92% of the digits in the centre of the sheet and 2% of those moved by two pixels. Why?**

- **A.** It has few parameters
- **B.** It has a different weight for each pixel, so it learned the digits only in that spot
- **C.** Moved digits are harder for us too

<details>
<summary>Answer</summary>

**B.** For it, pixel 40 and pixel 41 are any two columns of a table. Moving the digit changes the whole input.

</details>

**2. What does it mean that a convolution shares its weights?**

- **A.** It uses the same numbers in every position
- **B.** It uses another network's weights
- **C.** It splits the weights among several computers

<details>
<summary>Answer</summary>

**A.** A kernel that finds an edge on the left finds it on the right too. You need fewer parameters and fewer examples.

</details>

**3. In a simple recurrent network, what happens to the memory of the first word?**

- **A.** It stays intact
- **B.** It grows at every step
- **C.** It shrinks by a certain share at every step, so it fades quickly

<details>
<summary>Answer</summary>

**C.** Multiplying eighty times by a number below 1 leads almost to zero. It is the vanishing gradient, seen along time.

</details>

**4. What is a gate for?**

- **A.** To decide how much of the note to rewrite and how much to leave as it is
- **B.** To block unauthorised users
- **C.** To make the network faster

<details>
<summary>Answer</summary>

**A.** If the gate stays almost shut, the state is passed forward almost identical and the memory lasts.

</details>

**5. A battery-powered sensor measures the vibrations of a motor. Which model do you try first?**

- **A.** A transformer with a billion parameters
- **B.** A dense network on each single value
- **C.** A small convolutional network over time

<details>
<summary>Answer</summary>

**C.** The pattern of the vibration can appear at any moment, there is little data and the device is tiny.

</details>

## Go deeper

- [Dive into Deep Learning: convolutional networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html)
- [Understanding LSTM networks (Christopher Olah)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [An empirical evaluation of convolutional and recurrent networks for sequences](https://arxiv.org/abs/1803.01271)

---

[← 28. The network does not learn: how to find the problem](../28-training-debugging/README.md) &nbsp;·&nbsp; [30. Embeddings: representing meaning with vectors →](../30-embeddings/README.md)
