[ML Engineer from scratch](../../../README.md) / [Language models and recommendations](../README.md)

# Learning with few labelled data

1,297 images in the archive and time to label 40. Ordinary training stops at 75%. With self-training, graphs, self-supervised learning and active learning, the same 40 labels get to 97.6%: almost like having them all.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/31-few-labels/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/few-labels)

## Why you need it

A small museum has scanned its registers. Thousands of handwritten pages, full of inventory numbers. It wants a program that reads them. The images are all there already. What is missing is the labels: somebody should look at them one by one and write "this is a 7".

You have one person for one afternoon, and they will label **40**.

It is the most common situation there is. Data pile up by themselves, labels cost money. And sometimes a lot of it: an X-ray needs a doctor, a contract needs a lawyer, and for a fault you have to wait until it happens.

![How much more labels help, and what can be done without them](figures/curve.en.svg)

*With ten different draws for each number of labels.*

The blue line is ordinary training. With 40 labels the model reads three digits out of four, and to get to 98% it needs more than a thousand. The green dot instead uses **the same 40 labels**, and you will get there by the end of this lesson. The whole difference is in the other 1,257 images, the ones nobody has looked at.

You will build five tools:

- **self-training**, in which the model labels data by itself, with its risks;
- **labels that flow along a graph**, from an image to its neighbours;
- **self-supervised learning**, to learn how to look before knowing what you are looking at;
- **active learning**, that is, choosing well which 40 to label;
- **weak supervision**, when instead of labels you have rough rules.

You need logistic regression, clustering, embeddings and the training loop in PyTorch. In the lesson on fine-tuning you have already seen the basic idea applied to text: here you look at it closely, and find out that it has relatives.

## How it works

### Why unlabelled images are useful

It looks like magic: how can an image teach something if you do not know its answer? Look at these points.

![From two labels to all of them, passing from neighbour to neighbour](figures/graph.en.svg)

*On the left only two points have a label. On the right the label has passed from neighbour to neighbour.*

With the two coloured points alone, you would draw a straight line in the middle, and you would be wrong. It is the grey ones that show you the data form **two curves**. They do not say what the groups are called, they say **what shape they have**.

Everything that follows rests on one assumption: **similar things have the same answer**. When it is true, unlabelled data help enormously. When it is false, they do damage.

### Self-training: the model does its own homework

The first idea is almost trivial:

1. you train the model on the 40 labels;
2. you have it read the other images;
3. where it is very sure, you take its answer as good;
4. you retrain on everything, and start again.

The answer the model gave itself is called a **pseudo-label**:

$$
\tilde{y} = \arg\max_c\, p(c \mid x) \qquad \text{if} \quad \max_c\, p(c \mid x) > \tau
$$

- $p(c \mid x)$ is the probability the model gives to digit $c$ for image $x$;
- $\arg\max$ is the digit with the highest probability;
- $\tau$ (tau) is the confidence threshold, for example 0.8.

The risk is obvious: if the model is sure of something wrong, it now **studies** it as if it were true, and becomes even more convinced. And there is a second, more hidden risk, which you will see in step 2.

### Labels that flow along a graph

The second idea takes the drawing above literally. You build a **graph**: each image is a node, linked to the 7 images that resemble it most. Then the known labels flow along the links, like ink on blotting paper:

$$
F \leftarrow \alpha\, S F + (1 - \alpha)\, Y
$$

- $Y$ is a table with one row per image and one column per digit: it holds a 1 where the label is known, zero elsewhere;
- $F$ has the same shape, and holds how much "ink" of each digit has reached each image;
- $S$ says who is whose neighbour, so $S F$ means "take the ink from your neighbours";
- $\alpha$, for example 0.95, is the share taken from the neighbours. The rest keeps the starting labels in place.

You repeat it a few dozen times. In the end each image takes the digit it has received most ink of. There is no trained model: only the similarities count.

### Self-supervised: recognising your twin

The methods so far compare pixel with pixel. But two 7s written by different people, one more slanted than the other, have very different pixels. You would need a representation that ignores the slant and looks at the shape.

You can get it **without labels**, with a game. Take an image and make two variants of it: one slightly rotated, the other shifted, both dirtied with noise. They are **twins**. Mix them with those of other images and ask the network: "which one is your twin?"

![The training without labels: recognising your twin](figures/twins.en.svg)

*The variants are produced by the code of step 4.*

We know the right answer, because we made the variants. To win, the network has to learn what stays the same when a digit is rotated or shifted: its shape. It is called **contrastive learning**, and the loss is a cross-entropy you already know:

$$
\text{loss}_i = -\ln \frac{e^{\,\text{sim}(z_i,\, z_j) / T}}{\sum_{k \neq i} e^{\,\text{sim}(z_i,\, z_k) / T}}
$$

- $z_i$ is the vector the network produces for variant $i$, and $z_j$ that of its twin;
- $\text{sim}$ is the cosine, that is, how much they point in the same direction;
- in the denominator there are all the other variants of the group;
- $T$ is the **temperature**: the lower it is, the more it matters to beat the most similar rivals.

Let us do the sum with a twin at 0.9 and two strangers at 0.1 and 0.2, with $T = 0.2$. The exponentials are $e^{4.5} = 90$, $e^{0.5} = 1.6$ and $e^{1} = 2.7$. The twin takes $90 / 94.3 = 95\%$, and the loss is just 0.05. If the strangers were at 0.9 too, it would take 33% and the loss would rise to 1.1.

It is the same spirit as the covered words in the lesson on fine-tuning: a task nobody cares about, which forces you to understand in order to solve it. Afterwards, a simple classifier is added on top of the vectors, and for that one 40 labels are worth much more.

### Active learning: choosing what to ask

So far the 40 images were drawn at random. But if you can choose which ones to show the person, which do you choose?

![Three ways of choosing which images to have labelled](figures/choose.en.svg)

*The colour shows the group, the white rings the images chosen.*

- **Typical.** You group the images with k-means and take the one in the middle of each group. This way you cover all the cases, with no duplicates.
- **Uncertain.** You ask the model where it hesitates. It is measured with the **margin**, the distance between the two most likely answers: 0.45 against 0.44 means "I have no idea".

It would seem obvious that the uncertain ones are better, because they teach more. You will soon see that it depends on **when** you ask.

### Weak supervision: rules instead of labels

Sometimes you do not even have 40 labels, but you have someone who knows the trade: "if it says *fire* it is urgent", "if it is all in capitals it is usually urgent". They are imperfect rules, which are often silent and sometimes contradict each other.

![Five imperfect rules vote, and the more reliable ones count more](figures/rules.en.svg)

*Yes means urgent, a dash means the rule is silent. In the last row the rules saying yes are the majority, but they lose.*

**Weak supervision** lets them all vote, but not as equals. The right weight for a rule that is right with probability $a$ is the same logarithm you met with naive Bayes:

$$
\text{weight} = \ln \frac{a}{1 - a}
$$

A rule that is right in 95% of cases weighs $\ln 19 = 2.9$. One that is right in 60% weighs $\ln 1.5 = 0.4$. The first is worth **seven** of the second.

One problem is left: how do you know how reliable a rule is, if you do not have the answers? By looking at **how much it agrees with the others**. Whoever often agrees with the majority is probably right; you recompute the weights, hold the vote again, and repeat until the numbers settle.

## Build it

### Step 1: how much 40 labels are worth

We use a real dataset, included in scikit-learn: 1,797 handwritten digits, 8×8 pixels. We set 500 aside for the mark. We know the answer for the other 1,297, but pretend we do not: we will look at it only for the images "labelled by the person".

The result depends a lot on **which** 40 images come up, so we repeat every trial with 10 different draws.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

images, digit = load_digits(return_X_y=True)               # 1,797 handwritten digits, 8x8 pixels
rng = np.random.default_rng(0)
order = rng.permutation(len(images))
X, y = images[order[:1297]] / 16, digit[order[:1297]]      # the archive: y is hidden from us...
X_test, y_test = images[order[1297:]] / 16, digit[order[1297:]]          # ...and 500 for the mark

def draw(n, seed):                                         # n images to label, chosen at random
    r = np.random.default_rng(seed)
    while True:
        chosen = r.choice(len(X), n, replace=False)
        if len(set(y[chosen])) == 10: return chosen        # at least one of each digit

def fit(A, labels): return LogisticRegression(max_iter=2000, C=1.0).fit(A, labels)
def average(result, n=40, times=10):                       # the same trial with different draws
    return np.mean([result(draw(n, seed)) for seed in range(times)])

for n in (20, 40, 80, 200, 1297):
    marks = [fit(X[c], y[c]).score(X_test, y_test) for c in (draw(n, s) for s in range(10))]
    print(f"{n:5d} labels: {np.mean(marks):.1%}   from {min(marks):.0%} to {max(marks):.0%}")
```
```text
   20 labels: 60.2%   from 49% to 65%
   40 labels: 74.7%   from 68% to 82%
   80 labels: 87.5%   from 83% to 90%
  200 labels: 93.1%   from 90% to 94%
 1297 labels: 97.8%   from 98% to 98%
```

With 40 labels you get 74.7% on average, and a lucky or unlucky draw is enough to swing between 68 and 82. Keep this spread in mind when somebody shows you **a single** result with few data.

### Step 2: self-training, twice

`self_training` is the four-move loop. Only the way of choosing the images to add changes: all those above the threshold, or the surest **for each digit**, 10 in the first round, 20 in the second and so on.

```python
def self_training(labelled, answers, choose, rounds=10):
    """The model labels some images by itself, then studies them together with the human labels"""
    model = fit(X[labelled], answers)
    for r in range(1, rounds + 1):
        p = model.predict_proba(X)
        guess, sure = p.argmax(1), p.max(1)
        sure[labelled] = 0                                 # these already have a human answer
        new = choose(guess, sure, r)
        model = fit(np.r_[X[labelled], X[new]], np.r_[answers, guess[new]])
    return model, np.bincount(guess[new], minlength=10)

def above_threshold(guess, sure, r): return np.flatnonzero(sure > 0.8)
def surest_of_each_digit(guess, sure, r):                  # 10 for each digit, then 20, then 30...
    mine = [np.flatnonzero((guess == digit) & (sure > 0)) for digit in range(10)]
    return np.concatenate([i[np.argsort(-sure[i])][:10 * r] for i in mine])

print(f"no self-training       {average(lambda c: fit(X[c], y[c]).score(X_test, y_test)):.1%}")
for choose in (above_threshold, surest_of_each_digit):
    mark = average(lambda c: self_training(c, y[c], choose)[0].score(X_test, y_test))
    added = self_training(draw(40, 0), y[draw(40, 0)], choose)[1]
    print(f"{choose.__name__:22s} {mark:.1%}   added per digit, first draw: {added}")
```
```text
no self-training       74.7%
above_threshold        46.3%   added per digit, first draw: [214 208   0   0  98   0   0 164   0   0]
surest_of_each_digit   88.1%   added per digit, first draw: [100 100 100 100 100 100 100 100 100 100]
```

The version you find in almost every explanation, the one with the threshold, is **almost 30 points worse**. The reason is in the last column:

![Images added for each digit: without a limit, the first in line take everything](figures/rich.en.svg)

*One of the ten draws. The height is the number of pseudo-labels accepted.*

At the start the model is a little surer about 0s and 1s. It adds many of them, so in the next round it is even surer, and it calls other digits 0 and 1 too. Within a few rounds six digits out of ten have disappeared. It is a vicious circle, the same feedback loop found in recommender systems.

With a fixed number for each digit the circle is broken, and you rise to 88.1%. The algorithm is identical, what changes is a rule of common sense.

### Step 3: the graph

The 500 test images enter the graph too, **without** their answer: here there is no model to apply afterwards, the images to be read must already be on the paper. It is called *transductive* learning. It is fine for an archive that is already all there, like the museum's, less so for a service that receives new images every minute.

```python
def neighbour_graph(A, k=7):
    """S[i, j] > 0 if one of the two images is among the k nearest to the other"""
    sq = (A ** 2).sum(1)
    d = sq[:, None] + sq - 2 * A @ A.T                     # squared distances, without a loop
    np.fill_diagonal(d, np.inf)
    W = np.zeros_like(d)
    np.put_along_axis(W, np.argsort(d, 1)[:, :k], 1.0, axis=1)
    W = np.maximum(W, W.T)
    root = np.sqrt(W.sum(1))
    return (W / root[:, None] / root).astype("float32")    # whoever has many friends weighs less

def spread(S, labelled, answers, alpha=0.95, steps=50):
    """The known labels flow along the graph, from neighbour to neighbour"""
    Y = np.zeros((len(S), 10), "float32")
    Y[labelled, answers] = 1
    F = Y.copy()
    for _ in range(steps):
        F = alpha * S @ F + (1 - alpha) * Y
    return F.argmax(1)

graph = neighbour_graph(np.r_[X, X_test])                  # the test images are in, without answers
mark = average(lambda c: (spread(graph, c, y[c])[len(X):] == y_test).mean())
print(f"labels spread on the graph: {mark:.1%}")
```
```text
labels spread on the graph: 90.8%
```

90.8% without training anything. Digits are a favourable case: two images close to each other almost always show the same digit.

### Step 4: learning to look, without labels

`variant` creates a variant: it rotates by up to about 17 degrees, resizes, shifts and adds noise. The network uses **convolutional** layers (`Conv2d`): instead of looking at all the pixels together, they slide small 3×3 filters over the image, so they recognise a stroke wherever it is. `MaxPool2d` halves the resolution, keeping the strongest value of each little square.

In the loop, `twice` holds the two variants of each image, one half after the other. So the twin of number 3 is at position `3 + len(batch)`: that is what `roll` computes. In the whole training `y` **never appears**.

```python
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)

def picture(A): return torch.tensor(A, dtype=torch.float32).view(-1, 1, 8, 8)
def variant(x):                                            # a slightly crooked, noisy photocopy
    n = len(x)
    turn, size = (torch.rand(n) - 0.5) * 0.6, 1 + (torch.rand(n) - 0.5) * 0.3
    move = (torch.rand(n, 2) - 0.5) * 0.5
    top = torch.stack([size * turn.cos(), -turn.sin(), move[:, 0]], 1)
    bottom = torch.stack([turn.sin(), size * turn.cos(), move[:, 1]], 1)
    grid = F.affine_grid(torch.stack([top, bottom], 1), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False) + 0.1 * torch.randn_like(x)

def small_network():
    return nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 48, 3, padding=1),
                         nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(),
                         nn.Flatten(), nn.Linear(48 * 16, 128))

untrained, encoder = small_network(), small_network()
head = nn.Sequential(nn.ReLU(), nn.Linear(128, 64))        # used only during this training
opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=1e-3)
photos = picture(X)                                        # 1,297 images, and not one label
for epoch in range(1, 31):
    for batch in torch.randperm(len(photos)).split(256):
        if len(batch) < 100: continue
        twice = torch.cat([variant(photos[batch]), variant(photos[batch])])
        z = F.normalize(head(encoder(twice)), dim=1)
        similar = (z @ z.T / 0.2).fill_diagonal_(-1e9)     # an image is not compared with itself
        twin = torch.arange(len(z)).roll(len(batch))       # where its other variant is
        loss = F.cross_entropy(similar, twin)              # "which one is your twin?"
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 10 == 0: print(f"epoch {epoch}: loss {loss.item():.2f}")

@torch.no_grad()
def features(network, A): return 8 * F.normalize(network(picture(A)), dim=1).numpy()

for name, net in {"untrained network": untrained, "self-supervised": encoder}.items():
    A, A_test = features(net, X), features(net, X_test)
    few = average(lambda c: fit(A[c], y[c]).score(A_test, y_test))
    print(f"{name:18s} 40 labels {few:.1%}   all the labels {fit(A, y).score(A_test, y_test):.1%}")
```
```text
epoch 10: loss 4.11
epoch 20: loss 3.72
epoch 30: loss 3.50
untrained network  40 labels 66.7%   all the labels 97.4%
self-supervised    40 labels 83.2%   all the labels 98.8%
```

Two comparisons to read calmly.

- **With 40 labels**: 83.2% against the 66.7% of the same network without pre-training, and against the 74.7% on pixels. The vectors have become more useful without anybody saying what a 7 is.
- **With all the labels**: the difference shrinks to little more than a point. If labels are plentiful, pre-training matters much less.

### Step 5: choosing the 40 images

`typical` takes the image closest to the centre of each k-means group. `uncertain` starts from 20 random images, then asks 10 at a time for those with the smallest margin.

```python
from sklearn.cluster import KMeans

def typical(A, n, seed):                                   # one image from the middle of each group
    groups = KMeans(n, n_init=3, random_state=seed).fit(A)
    return groups.transform(A).argmin(0)                   # the closest to each centre

def uncertain(A, n, seed, start=20):                       # 20 at random, then the hardest ones
    chosen = list(draw(start, seed))
    while len(chosen) < n:
        p = np.sort(fit(A[chosen], y[chosen]).predict_proba(A), axis=1)
        margin = p[:, -1] - p[:, -2]                       # small: it hesitates between two digits
        margin[chosen] = 9
        chosen += list(np.argsort(margin)[:10])            # ask the person for these ten
    return chosen

ways = {"at random": lambda A, n, seed: draw(n, seed), "typical": typical, "uncertain": uncertain}
for name, pick in ways.items():
    print(f"{name:10s}", end="")
    for n in (40, 200):
        chosen = [pick(X, n, seed) for seed in range(10)]
        mark = np.mean([fit(X[c], y[c]).score(X_test, y_test) for c in chosen])
        print(f"   {n} labels {mark:.1%}", end="")
    print()
```
```text
at random    40 labels 74.7%   200 labels 93.1%
typical      40 labels 88.9%   200 labels 94.8%
uncertain    40 labels 83.0%   200 labels 96.4%
```

With 40 labels the typical ones win: 88.9% against 74.7%. **Fourteen points for free**, without changing the model, only by choosing what to show the person. With 200 labels the uncertain ones move ahead.

It makes sense: a beginner learns from classic examples, an expert from hard cases. When the model knows nothing yet, its uncertainty is just confusion.

### Step 6: all together

Now we combine: the vectors from step 4, the 40 typical images chosen on those vectors, the graph from step 3 built with those vectors.

```python
both = neighbour_graph(np.r_[A, A_test])                   # the graph, on self-supervised features
marks = []
for seed in range(10):
    c = typical(A, 40, seed)                               # 40 typical images, labelled by a person
    marks.append((spread(both, c, y[c])[len(X):] == y_test).mean())
print(f"features + typical images + graph, 40 labels: {np.mean(marks):.1%}, worst {min(marks):.1%}")
```
```text
features + typical images + graph, 40 labels: 97.6%, worst 96.4%
```

![What forty labels can do, compared with having them all](figures/ladder.en.svg)

*Average accuracy on the 500 test images.*

**97.6% with 40 labels**, against the 97.8% of ordinary training, which uses 1,297. And even the worst of the ten trials is at 96.4%: luck has disappeared too.

Do not expect such a miracle everywhere. Digits are tidy, centred, all the same size. The lesson to take away is another: each idea takes different information from the unlabelled data, and that is why **they add up**.

### Step 7: rules that vote

Let us change problem: 3,000 messages, to be divided into urgent and not urgent, and five rules written by people who work in customer service. In the simulation we know how reliable each one is (`accuracy`), but the method does not see it: it estimates it by itself, from the agreements.

```python
urgent = rng.random(3000) < 0.3                            # 3,000 messages: this column is hidden
accuracy = np.array([0.95, 0.85, 0.70, 0.60, 0.60])        # and so is this: how good each rule is
speaks = rng.random((3000, 5)) < [0.30, 0.50, 0.80, 0.90, 0.90]          # a rule may say nothing
right = rng.random((3000, 5)) < accuracy
votes = np.where(speaks, np.where(right, 1, -1) * np.where(urgent, 1, -1)[:, None], 0)

p = 0.5 + 0.5 * votes.sum(1) / np.maximum(np.abs(votes).sum(1), 1)       # start: a simple majority
for _ in range(30):
    agree = np.where(votes == 1, p[:, None], 1 - p[:, None])             # is each vote right?
    trust = (agree * speaks).sum(0) / speaks.sum(0)        # accuracy of each rule, estimated
    evidence = votes @ np.log(trust / (1 - trust)) + np.log(p.mean() / (1 - p.mean()))
    p = 1 / (1 + np.exp(-evidence))                        # votes weighed by trust
tie = rng.random(3000) < 0.5
simple = np.where(votes.sum(1) == 0, tie, votes.sum(1) > 0)
print("true accuracy     ", accuracy, "\nestimated accuracy", trust.round(2))
print(f"majority {(simple == urgent).mean():.1%},",
      f"weighed by trust {((p > 0.5) == urgent).mean():.1%}")
```
```text
true accuracy      [0.95 0.85 0.7  0.6  0.6 ]
estimated accuracy [0.95 0.87 0.69 0.61 0.6 ]
majority 76.3%, weighed by trust 85.2%
```

Compare the first two lines: without seeing **a single right answer**, the method has rebuilt the reliability of each rule with an error of two points at most. Weighing the votes takes you from 76.3 to 85.2%.

It works because the rules make mistakes **independently** of each other. If two rules were the same one written in two ways, they would always agree and look extremely reliable.

Run it: `python learn.py run 31`.

## In production

### With scikit-learn

Self-training and graph are ready-made. The convention is to write `-1` where the label is missing.

```python
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

partial = np.full(len(X), -1)                              # -1 means "nobody has labelled it"
c = typical(X, 40, seed=0)
partial[c] = y[c]

spreading = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(X, partial)
training = SelfTrainingClassifier(LogisticRegression(max_iter=2000), criterion="k_best", k_best=50)
print(spreading.score(X_test, y_test), training.fit(X, partial).score(X_test, y_test))
```

The graph gets to 95.6%. `SelfTrainingClassifier` stops at 65.6%, **worse** than not using it: it chooses the surest overall, not for each class, and it is the problem of step 2 again. If you use it, check how many pseudo-labels each one receives.

### Where to start, in a real project

1. **A model already trained by others.** For images and texts do not redo step 4 from scratch: take a public self-supervised model, which has seen millions of examples, and use its vectors. It is almost always the biggest gain, and costs an hour of work.
2. **Choose well what to label.** First the typical ones, then the uncertain ones.
3. **Label another 200 things.** It sounds trivial, but it often beats a week of refined methods.
4. **Only then** add self-training or a graph.

| Method | When it pays | What to watch out for |
|---|---|---|
| **Pre-trained model** | Images, texts, sounds | Does its world resemble yours? |
| **Active learning** | You can choose what to label | The test set must be drawn separately |
| **Self-training** | The starting model is already decent | Classes that disappear |
| **Graph** | Fixed archive, reliable similarities | Does not easily accept new data |
| **Weak supervision** | There are experts, rules, old systems | Rules that copy each other |

In neural networks self-training has a widely used variant, **FixMatch**: the pseudo-label is computed on a version of the image that has barely been touched, and the same answer is demanded on a badly damaged version. It joins pseudo-labels with the variants of step 4.

### Getting help from an LLM

Today you can ask a language model for a first label: "is this message urgent?". It is weak supervision with a very good rule. The same precautions apply: label 200 random examples by hand, measure how often it goes wrong and **on which cases**, then decide. Also check whether the terms of the service let you train a model on its answers, and whether you may send it those data.

### How much a label costs

A sum to do before starting. If a person takes 5 minutes per X-ray, 1,300 labels are 108 hours of work. Forty are little more than 3 hours. But if 5 seconds per image are enough, 1,300 labels take less than two hours, and this whole lesson is not needed.

### Instructions first, labels later

Have two people label the same 50 examples. If they disagree on 10, the problem is not the model: it is the question. Write a page of instructions with the doubtful cases, and only then start with the rest.

## Where it breaks

**You take the test set from the images chosen with active learning.** They are the hardest or the most typical ones, not a sample of reality. Draw the test set at random, first, and do not touch it again.

**You accept pseudo-labels without counting them by class.** The average accuracy may look decent while two classes have disappeared. Always print how many each one receives.

**The unlabelled data come from somewhere else.** If the archive also contains letters, self-training will turn them into digits with great confidence. Remove the intruders first, with what you have seen about anomaly detection.

**You create variants that change the answer.** A 6 upside down is a 9. Before deciding how to modify the images, ask yourself whether a person would still give the same label.

**You show a single result.** With 40 labels luck is worth 14 points. Repeat with different draws and report the mean and the worst case.

**You keep refining instead of labelling.** If the person is available and the work is quick, another 200 labels are the best move, the most boring and the most ignored.

## Key terms

| Term | What it means |
|---|---|
| Semi-supervised learning | Using a few labelled examples and many unlabelled ones together |
| Self-training | The model labels by itself the examples it is sure about |
| Pseudo-label | A label given by the model, not by a person |
| Neighbour graph | Every example linked to those that resemble it most |
| Label spreading | The known labels flowing along the graph |
| Transductive learning | It learns to answer only on the examples already in front of it |
| Self-supervised learning | A task whose answers are taken from the data themselves |
| Contrastive learning | Bringing variants of the same thing closer, pushing the others apart |
| Convolution | A small filter that slides over the whole image |
| Active learning | Choosing which examples to have labelled |
| Margin | The distance between the two most likely answers |
| Weak supervision | Combining imperfect rules or sources in place of labels |

## Exercise: Forty labels, well spent

The four gears of the lesson, one for each idea.

- **`balanced_pseudo_labels`** accepts the surest answers, but the same number for each class. *Hint: for each class consider only the images to which the model gives exactly that answer.*
- **`spread`** makes the labels flow along the graph. *Hint: in each round `F = alpha * S @ F + (1 - alpha) * Y`.*
- **`most_uncertain`** chooses what to have labelled. *Hint: sort by margin, the difference between the two highest probabilities.*
- **`weighted_vote`** joins imperfect rules. *Hint: a rule that is right with probability $a$ weighs $\ln(a / (1 - a))$; a silent one is worth 0.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 31
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Three rules vote: the first, right in 90% of cases, says "urgent"; the other two, right in 70%, say "no". Who wins, if urgent and not urgent are equally frequent? *Hint: $\ln 9 = 2.2$ and $\ln 2.33 = 0.85$.*
2. **The intruders.** Add 300 images of pure noise to the unlabelled images and repeat the balanced `self_training`. How much do you lose? *Hint: you can generate them with `rng.random((300, 64))`. Then try to remove them by looking at the distance from the fifth neighbour.*
3. **Typical first, uncertain later.** Write a strategy that takes 40 typical images and then 160 uncertain ones. Does it beat both the others with 200 labels? *Hint: in `uncertain` only replace the starting 20.*
4. **Wrong variants.** In step 4 take the rotation up to 180 degrees. What happens, and which digits get confused most? *Hint: look at the accuracy of 6 and 9 separately.*

**Done when** you have taken a dataset of your own with at least 500 items, labelled 50 of them choosing well and another 100 at random for the test, and have a chart comparing ordinary training with at least two methods from this lesson, over five different draws.

## Check your understanding

**1. In self-training the model adds by itself all the images it is sure about. Why does the result collapse here from 75 to 46%?**

- **A.** Unlabelled images are always harmful
- **B.** The digits it starts out surest about take over the training, and the others disappear
- **C.** The 80% threshold is too high

<details>
<summary>Answer</summary>

**B.** The more examples a digit gets, the surer the model becomes, and the more it adds. An equal number per digit breaks the circle.

</details>

**2. Where does the right answer come from in self-supervised learning?**

- **A.** From another, larger model
- **B.** From the data themselves: for example, knowing which two variants come from the same image
- **C.** From people paid to label

<details>
<summary>Answer</summary>

**B.** We created the variants, so the answer is known without asking anybody.

</details>

**3. You have a budget for 40 labels and no model yet. Which images do you have labelled?**

- **A.** The typical ones, one for each group of similar images
- **B.** Those the model is most uncertain about
- **C.** The first 40 in the archive

<details>
<summary>Answer</summary>

**A.** At the start the uncertainty of a model that knows nothing is not good advice. The typical ones cover all the cases.

</details>

**4. Two rules vote "urgent" and three vote "not urgent". Can "urgent" win?**

- **A.** No, the majority wins
- **B.** Yes, if the two rules are much more reliable
- **C.** Only if a person checks

<details>
<summary>Answer</summary>

**B.** A rule that is right 95% of the time weighs as much as seven rules that are right 60% of the time.

</details>

**5. You chose the images to label with active learning. Can you use some of them as a test set?**

- **A.** Yes, they are labels like any other
- **B.** Yes, if there are at least 100
- **C.** No: they are the hardest cases, not a sample of the real ones

<details>
<summary>Answer</summary>

**C.** The mark must describe the world as it is. The test set is always drawn at random, and set aside first.

</details>

## Go deeper

- [scikit-learn: Semi-supervised learning](https://scikit-learn.org/stable/modules/semi_supervised.html)
- [A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709)
- [Lilian Weng: Learning with not Enough Data](https://lilianweng.github.io/posts/2021-12-05-semi-supervised/)

---

[← 30. Fine-tuning a transformer with Hugging Face](../30-finetuning-transformers/README.md) &nbsp;·&nbsp; [32. Fine-tuning with LoRA →](../32-lora-finetuning/README.md)
