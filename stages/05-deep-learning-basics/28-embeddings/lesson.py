"""Embeddings: representing meaning with vectors

How does a computer know that cat and dog are more alike than cat and truck? It finds out from texts, and you build the system that does it: first by counting words, then with a small network.
https://futureintelligence.space/academy/paths/ml-engineer/embeddings
"""
import numpy as np

words = ["cat", "dog", "car"]
one_hot = np.eye(3)
print("one-hot   cat·dog", one_hot[0] @ one_hot[1], "  cat·car", one_hot[0] @ one_hot[2])

chosen = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])      # [animal, vehicle], written by hand
unit = chosen / np.linalg.norm(chosen, axis=1, keepdims=True)
print(f"by hand   cat·dog {unit[0] @ unit[1]:.2f}  cat·car {unit[0] @ unit[2]:.2f}")

import random
random.seed(0)

groups = {"animal": ["cat", "dog", "horse"], "vehicle": ["car", "truck", "van"],
          "royal": ["king", "queen"], "common": ["man", "woman"],
          "male": ["king", "man"], "female": ["queen", "woman"]}
sentences = {"animal": ["the {} eats fresh food", "the {} sleeps near the fire",
                        "a hungry {} eats meat"],
             "vehicle": ["the {} needs fuel now", "the {} stops at the garage",
                         "a noisy {} burns fuel"],
             "royal": ["the {} wears a golden crown", "the {} sits on the throne"],
             "common": ["the {} works in an office", "the {} waits for the bus"],
             "male": ["the {} shaves his beard", "the {} is a father"],
             "female": ["the {} combs her long hair", "the {} is a mother"]}

corpus = []
for _ in range(4000):
    kind = random.choice(list(groups))
    corpus.append(random.choice(sentences[kind]).format(random.choice(groups[kind])).split())

vocab = sorted({w for s in corpus for w in s})
index = {w: i for i, w in enumerate(vocab)}
counts = np.zeros((len(vocab), len(vocab)))
for s in corpus:
    for i, w in enumerate(s):
        for j in range(max(0, i - 4), min(len(s), i + 5)):     # four words on each side
            if i != j: counts[index[w], index[s[j]]] += 1

for w in ("cat", "dog", "car"):
    print(w, {c: int(counts[index[w], index[c]]) for c in ("the", "eats", "fire", "fuel")})

total = counts.sum()
together = counts / total                                      # how often they are seen together
alone = together.sum(axis=1)                                   # how often each word appears
with np.errstate(divide="ignore"):
    pmi = np.log2(together / np.outer(alone, alone))           # against what chance would give
ppmi = np.maximum(pmi, 0)

for c in ("the", "eats", "fire", "fuel"):
    print(f"cat and {c:5s} PMI {pmi[index['cat'], index[c]]:5.2f}")

U, S, _ = np.linalg.svd(ppmi)
E = U[:, :10] * np.sqrt(S[:10])                                # ten numbers for each word
E /= np.linalg.norm(E, axis=1, keepdims=True)                  # length 1: dot product = cosine

def nearest(vector, skip=(), k=3):
    similarity = E @ (vector / np.linalg.norm(vector))
    best = [vocab[i] for i in np.argsort(-similarity) if vocab[i] not in skip][:k]
    return [(w, round(float(similarity[index[w]]), 2)) for w in best]

for w in ("cat", "truck", "king"):
    print(w, "->", nearest(E[index[w]], skip=[w]))

v = {w: E[index[w]] for w in vocab}
question = v["king"] - v["man"] + v["woman"]
print("king - man + woman ->", nearest(question, skip=["king", "man", "woman"], k=2))

rng = np.random.default_rng(0)
pairs = np.array([(index[w], index[s[j]]) for s in corpus for i, w in enumerate(s)
                  for j in range(max(0, i - 4), min(len(s), i + 5)) if i != j])
A = rng.normal(0, 0.1, (len(vocab), 10))                       # one vector per word
B = rng.normal(0, 0.1, (len(vocab), 10))                       # one per word, when it is context
sigmoid = lambda x: 1 / (1 + np.exp(-x))

losses = []
for step in range(6000):
    w, c = pairs[rng.integers(0, len(pairs), 128)].T
    fake = rng.integers(0, len(vocab), (128, 5))               # five random words for each real one
    context = np.column_stack([c, fake])
    target = np.zeros((128, 6)); target[:, 0] = 1              # 1 = really seen together
    p = sigmoid(np.einsum("nd,nkd->nk", A[w], B[context]))
    error = p - target
    step_a = np.einsum("nk,nkd->nd", error, B[context])
    step_b = error[:, :, None] * A[w][:, None]
    np.add.at(A, w, -0.05 * step_a)
    np.add.at(B, context, -0.05 * step_b)
    losses.append(-np.log(np.where(target == 1, p, 1 - p) + 1e-9).sum(axis=1).mean())

for start in (0, 1000, 5000):
    print(f"steps {start}-{start + 500}: mean loss {np.mean(losses[start:start + 500]):.2f}")

learned = A / np.linalg.norm(A, axis=1, keepdims=True)
for w in ("cat", "truck"):
    order = np.argsort(-(learned @ learned[index[w]]))
    print(w, "->", [vocab[i] for i in order if vocab[i] != w][:2])

documents = ["the horse sleeps near the fire", "the truck stops at the garage",
             "the queen sits on the throne", "a hungry dog eats meat"]
rarity = {w: np.log(len(corpus) / sum(w in s for s in corpus)) for w in vocab}

def embed(text):
    known = [w for w in text.split() if w in index]
    v = sum(rarity[w] * E[index[w]] for w in known)            # rare words weigh more
    return v / np.linalg.norm(v)

library = np.array([embed(d) for d in documents])
for query in ("noisy van burns fuel", "golden crown"):
    scores = library @ embed(query)
    shared = [len(set(query.split()) & set(d.split())) for d in documents]
    print(f"{query!r}: best is {documents[scores.argmax()]!r} ({scores.max():.2f})")
    print("   words in common with each document:", shared)
