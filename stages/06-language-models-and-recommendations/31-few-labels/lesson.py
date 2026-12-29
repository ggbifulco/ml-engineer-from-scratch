"""Learning with few labelled data

1,297 images in the archive and time to label 40. Ordinary training stops at 75%. With self-training, graphs, self-supervised learning and active learning, the same 40 labels get to 97.6%: almost like having them all.
https://futureintelligence.space/academy/paths/ml-engineer/few-labels
"""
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

both = neighbour_graph(np.r_[A, A_test])                   # the graph, on self-supervised features
marks = []
for seed in range(10):
    c = typical(A, 40, seed)                               # 40 typical images, labelled by a person
    marks.append((spread(both, c, y[c])[len(X):] == y_test).mean())
print(f"features + typical images + graph, 40 labels: {np.mean(marks):.1%}, worst {min(marks):.1%}")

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
