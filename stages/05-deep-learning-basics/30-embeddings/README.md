[ML Engineer from scratch](../../../README.md) / [Deep learning basics](../README.md)

# Embeddings: representing meaning with vectors

How does a computer know that cat and dog are more alike than cat and truck? It finds out from texts, and you build the system that does it: first by counting words, then with a small network.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/05-deep-learning-basics/30-embeddings/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/embeddings)

## Why you need it

You search "how do I change my password" in a site's help centre. The article you need exists, but it is titled "Resetting your login credentials". Hardly a word in common, and a traditional search does not find it.

To a computer words are only labels. "Password" and "credentials" are as different as "password" and "aubergine". You know the first two are about the same thing, but how do you explain that to a machine?

The answer is one of the most beautiful ideas in artificial intelligence: **represent every word with a vector, so that words with similar meanings have vectors close together**. That vector is called an **embedding**. At that point "are they alike?" stops being a philosophical question and becomes a calculation: the cosine similarity you met in the first lesson.

Embeddings are everywhere:

- they are the **first layer of every LLM**: they turn token ids into something you can do maths with;
- they power **search by meaning**, and therefore the RAG systems you will build later;
- they group similar tickets, find duplicates, recommend products.

In this lesson you build them from scratch, starting from a text and never telling the program what the words mean. You will see:

- where meaning can come from, if nobody explains it to you;
- how to go from counts to vectors, with **PMI** and SVD;
- how a small neural network does the same thing (**word2vec**);
- why *king − man + woman* gives *queen*;
- how to go from words to whole sentences, and from there to a search engine.

You need vectors and cosine (lesson 1), the SVD (lesson 2), logarithms and the sigmoid.

## How it works

### One number per word is not enough

From the last lesson every token has an id. Say `cat` is 5, `dog` is 9 and `car` is 6. Could we give these numbers straight to the network? No: it would be like saying that *car* is halfway between *cat* and *dog*, only because 6 is between 5 and 9.

A more honest solution is the **one-hot** vector: as many zeros as there are words in the vocabulary, and a single 1 in the word's position. With three words:

$$
\text{cat} = [1, 0, 0] \qquad \text{dog} = [0, 1, 0] \qquad \text{car} = [0, 0, 1]
$$

Now no word is "in between". But the dot product between two different words is always zero: they are all perpendicular, all **equally different**. On top of that the vectors are huge, one zero for each word in the vocabulary.

We need **dense** vectors: short ones, where every number says something. If we chose them by hand, we could use two qualities, "how much of an animal" and "how much of a vehicle":

![One-hot vectors, all perpendicular, and dense vectors, where cat and dog are close](figures/dense.en.svg)

*On the left every word goes its own way. On the right cat and dog point in almost the same direction.*

Writing the qualities of 100,000 words by hand is impossible. We have to get them from texts.

### Meaning is in the context

Read these sentences, in which one word is made up:

- *The **flumo** sleeps near the fire.*
- *I fed the **flumo**.*
- *The **flumo** scratched the sofa.*

You have never seen a flumo, but you already know it is a pet, probably a cat. You worked it out from the words **around** it. The linguist John Firth said it like this, in 1957: you know a word by the company it keeps.

It is an observation a computer can use, because company can be **counted**. Let us choose a window, say four words to the left and four to the right, and for each word note who is around it:

![Three sentences with the word highlighted and its context](figures/window.en.svg)

*cat and dog have the same context. van has a different one.*

The result is a table with one row per word and one column per context word. The rows of *cat* and *dog* look alike, that of *car* does not. **Each row is already an embedding**, however rough: a vector describing a word by the company it keeps.

### Counts mislead: PMI

There is a problem: the word most often near *cat* is *the*. But *the* is near everything, so it tells us nothing about *cat*. What matters is not how many times two words appear together, but **how many more times than by chance**.

In the lesson on probability you saw what happens when two events are independent: the probability of seeing them together is the product of the two probabilities. So let us compare what really happens with what would happen by chance:

$$
\text{PMI}(w, c) = \log_2 \frac{P(w, c)}{P(w)\,P(c)}
$$

Symbol by symbol: $w$ is the word, $c$ the context word, $P(w, c)$ is how often they appear together, $P(w)$ and $P(c)$ how often each one appears. PMI stands for *pointwise mutual information*.

Let us try with the numbers from the text we will use shortly. *cat* is part of 1.06% of the pairs, *eats* of 1.84%. If they had nothing to do with each other, we would see them together in $0.0106 \cdot 0.0184 = 0.0195\%$ of cases. Instead it happens in 0.1686%:

$$
\text{PMI}(\text{cat}, \text{eats}) = \log_2 \frac{0.1686}{0.0195} \approx \log_2 8.7 \approx 3.1
$$

Almost nine times more than chance: there is a link between the two. For *cat* and *the* the ratio is 1.09 and the PMI 0.12, almost nothing. The logarithm tidies things up: 0 means "as if by chance", and each extra point means "twice as much".

If two words never appear together, the ratio is 0 and the logarithm goes to $-\infty$. In practice only positive values are kept and the rest is replaced with zero. That is **PPMI**, where the first P stands for *positive*.

![PPMI table between five words and six contexts](figures/ppmi.en.svg)

*the is worth almost zero for everyone. The rows of cat and dog are almost identical, and so are those of car and truck.*

### From very long rows to short vectors

The rows of the table have one number for each word in the vocabulary: with 100,000 words, 100,000 numbers, almost all zero. And many columns say the same thing: *eats*, *food*, *sleeps*, *hungry* are all ways of saying "it is an animal".

You already have the right tool: the **SVD** finds by itself the few directions that sum up a table. In the linear algebra lesson it discovered film genres without anyone telling it. Here it does the same with words. We keep the first $k$ pieces:

$$
E = U_k \sqrt{\Sigma_k}
$$

$U_k$ is the first $k$ columns of $U$, $\Sigma_k$ the first $k$ singular values. Each row of $E$ is the embedding of a word: $k$ numbers, usually between 100 and 1,000 in real cases, 10 in ours.

The single numbers have no name: you will not find "this is animalness" written anywhere. What matters are the **distances**.

### Learning the vectors instead of counting: word2vec

Counting works, but with billions of words the table becomes unmanageable. In 2013 a group at Google proposed another road, **word2vec**: start from random vectors and correct them a little at a time, with gradient descent, while reading the text.

The trick is to invent a game. We show the network two words and ask: *were these two really close in the text, or did I pair them at random?*

- (`cat`, `eats`): a real pair, the right answer is 1;
- (`cat`, `garage`): a made-up pair, the right answer is 0.

Every word has two vectors: $\mathbf{a}_w$ when it is the central word, $\mathbf{b}_c$ when it acts as context. The prediction is the simplest you can imagine, a dot product turned into a probability by the sigmoid:

$$
P(\text{real pair}) = \sigma(\mathbf{a}_w \cdot \mathbf{b}_c)
$$

The loss is cross-entropy, with one real pair and $K$ words picked at random:

$$
\text{loss} = -\ln \sigma(\mathbf{a}_w \cdot \mathbf{b}_c) - \sum_{k=1}^{K} \ln\bigl(1 - \sigma(\mathbf{a}_w \cdot \mathbf{b}_{n_k})\bigr)
$$

The first term **pulls together** the vectors of words that belong together. The second **pushes apart** those of made-up pairs. The randomly picked words are called *negative samples*, and they really are needed: without them the laziest solution would be to give every word the same vector.

Why do *cat* and *dog* end up close, if they never appear in the same sentence? Because they have to get along with the **same** context words. Pulled in the same directions, they arrive in the same place.

Nobody cares about the game itself. When training is over the predictions are thrown away and the vectors are kept. It is a pattern you will meet often: you invent a task that is easy to mark, and what you really want is what the network learns in order to solve it.

### Differences have a meaning

Embeddings have a property that surprised everyone at the time. Not only positions carry meaning, but **directions** too:

$$
\mathbf{v}_{\text{king}} - \mathbf{v}_{\text{man}} + \mathbf{v}_{\text{woman}} \approx \mathbf{v}_{\text{queen}}
$$

![A parallelogram: man, woman, king, queen](figures/analogy.en.svg)

*The arrow from man to king and the one from woman to queen are almost the same. So are the other two.*

In words: take "king", remove what it shares with "man", add what "woman" brings. The explanation is in the contexts: *king* shares thrones and crowns with *queen*, and with *man* everything people say about a man. They are two separate ingredients, and the subtractions pull them apart.

Do not expect it to work every time: the famous examples are picked from the best ones. But the idea that directions in these spaces correspond to concepts has remained, and it holds inside LLMs too.

### From words to sentences

Search does not need vectors of words, but of sentences or paragraphs. The simplest way is to take the **mean** of the word vectors. As a starting point it works, but "the dog bites the man" and "the man bites the dog" give the same result.

Modern models use a transformer, which you will see in the next two lessons, and train it with the same game as word2vec applied to sentences. You collect pairs that go together, for example a question and its answer. Then you take a group of pairs, compute all the similarities and ask the model to recognise the right ones:

![Table of similarities between three questions and three documents](figures/contrastive.en.svg)

*For each question only one document is right. The others in the group act as negative examples, for free.*

For question $i$ the loss is a cross-entropy over one row of the table:

$$
\text{loss}_i = -\ln \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}
$$

$s_{ij}$ is the cosine similarity between question $i$ and document $j$; $\tau$ (tau) is a small number, such as 0.05, which makes the choice sharper. It is a perfectly ordinary softmax, in which the "classes" are the documents in the group. It is called **contrastive** training, because the model learns by contrast. The same technique, applied to images and captions, lets you search for a photo by describing it.

## Build it

Let us build embeddings in both ways, by counting and by learning, and use them for a small search by meaning.

### Step 1: the problem, in numbers

`np.eye(3)` creates the identity matrix: its rows are the three one-hot vectors. We compare them with vectors chosen by hand, where the first number says "animal" and the second "vehicle".

```python
import numpy as np

words = ["cat", "dog", "car"]
one_hot = np.eye(3)
print("one-hot   cat·dog", one_hot[0] @ one_hot[1], "  cat·car", one_hot[0] @ one_hot[2])

chosen = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])      # [animal, vehicle], written by hand
unit = chosen / np.linalg.norm(chosen, axis=1, keepdims=True)
print(f"by hand   cat·dog {unit[0] @ unit[1]:.2f}  cat·car {unit[0] @ unit[2]:.2f}")
```
```text
one-hot   cat·dog 0.0   cat·car 0.0
by hand   cat·dog 0.99  cat·car 0.22
```

With one-hot vectors a cat is as similar to a dog as it is to a car: zero in both cases. With dense vectors the difference is clear. Now let us make these numbers come out by themselves.

### Step 2: a text and its counts

We need a text where contexts are clear. We generate it: 4,000 short sentences, built by filling templates with randomly chosen words. There are animals, vehicles, rulers and ordinary people. *king* and *man* also appear in typically male sentences (the beard, the father), *queen* and *woman* in typically female ones.

Then we count: for each word, who is around it within four positions.

```python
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
```
```text
cat {'the': 228, 'eats': 163, 'fire': 74, 'fuel': 0}
dog {'the': 247, 'eats': 145, 'fire': 80, 'fuel': 0}
car {'the': 224, 'eats': 0, 'fire': 0, 'fuel': 153}
```

The rows of *cat* and *dog* have the same shape, that of *car* is different. The program does not know what a cat is, but the numbers already tell the story. Notice *the* as well, at the top for everyone while saying nothing about anyone.

### Step 3: from counts to PMI

`np.outer(alone, alone)` builds the table of the products $P(w) P(c)$, that is what we would expect from pure chance. We divide the real table by it and take the logarithm.

```python
total = counts.sum()
together = counts / total                                      # how often they are seen together
alone = together.sum(axis=1)                                   # how often each word appears
with np.errstate(divide="ignore"):
    pmi = np.log2(together / np.outer(alone, alone))           # against what chance would give
ppmi = np.maximum(pmi, 0)

for c in ("the", "eats", "fire", "fuel"):
    print(f"cat and {c:5s} PMI {pmi[index['cat'], index[c]]:5.2f}")
```
```text
cat and the   PMI  0.12
cat and eats  PMI  3.12
cat and fire  PMI  2.88
cat and fuel  PMI  -inf
```

*the*, which came first in the counts, is now worth almost zero. *eats* and *fire* stand out. With *fuel* the result is $-\infty$: the two words never met, and `np.maximum(pmi, 0)` brings it back to zero.

`np.errstate(divide="ignore")` is only there to silence the warning about the logarithm of zero, which we expect here.

### Step 4: ten numbers per word

The table has 51 rows and 51 columns. With the SVD we sum it up in 10 numbers per word, then bring each vector to length 1, so that the dot product is the same as the cosine. `nearest` looks for the words closest to a vector.

```python
U, S, _ = np.linalg.svd(ppmi)
E = U[:, :10] * np.sqrt(S[:10])                                # ten numbers for each word
E /= np.linalg.norm(E, axis=1, keepdims=True)                  # length 1: dot product = cosine

def nearest(vector, skip=(), k=3):
    similarity = E @ (vector / np.linalg.norm(vector))
    best = [vocab[i] for i in np.argsort(-similarity) if vocab[i] not in skip][:k]
    return [(w, round(float(similarity[index[w]]), 2)) for w in best]

for w in ("cat", "truck", "king"):
    print(w, "->", nearest(E[index[w]], skip=[w]))
```
```text
cat -> [('dog', 1.0), ('horse', 1.0), ('eats', 0.6)]
truck -> [('car', 1.0), ('van', 1.0), ('fuel', 0.57)]
king -> [('father', 0.89), ('is', 0.82), ('throne', 0.81)]
```

Near *cat* we find *dog* and *horse*, with similarity 1; near *truck* the other vehicles. In an artificial text like this one animals appear in identical sentences, so the vectors are practically the same. In a real text the similarities would be more nuanced, with *cat* closer to *dog* than to *horse*.

*king*, instead, is surrounded by words on a similar topic: *father*, *throne*. That is normal: an embedding built this way puts close together both things that are **alike** and things that **often go together**.

![The ten nouns laid out on a plane](figures/space.en.svg)

*The vectors have ten numbers. Here they are projected onto the two directions along which the ten nouns vary most: three well-separated groups.*

### Step 5: doing sums with words

Let us try the analogy. From the results we remove the three starting words, which would obviously be very close.

```python
v = {w: E[index[w]] for w in vocab}
question = v["king"] - v["man"] + v["woman"]
print("king - man + woman ->", nearest(question, skip=["king", "man", "woman"], k=2))
```
```text
king - man + woman -> [('queen', 1.0), ('mother', 0.88)]
```

*queen*, in first place. The program read 4,000 sentences and never saw it written that a queen is the female version of a king: it worked it out from thrones, beards and long hair. In second place comes *mother*, which makes sense too.

### Step 6: learning instead of counting

Now word2vec's road. We line up all the word-context pairs, then at each step pick 128 real ones and put five random words next to each. For every word we start from 10 random numbers.

The gradient is the same as in the lesson on cross-entropy: with sigmoid and cross-entropy the error is simply *prediction minus right answer*. Multiplied by the other vector of the pair, it tells you how to move the first one.

```python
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
```
```text
steps 0-500: mean loss 1.90
steps 1000-1500: mean loss 1.76
steps 5000-5500: mean loss 1.75
cat -> ['dog', 'horse']
truck -> ['van', 'car']
```

Two lines deserve an explanation.

- `np.einsum("nd,nkd->nk", ...)` computes many dot products in one go: for each of the 128 words (`n`), with each of the 6 contexts (`k`), it sums over the 10 dimensions (`d`).
- `np.add.at(A, w, ...)` is needed because a word can appear several times in the same group. With a plain `A[w] -= ...` NumPy would keep only the last correction, while `add.at` adds them all.

The loss goes down only a little, and that should not worry you: many made-up pairs happen to be real pairs, so the game cannot always be won. What we care about are the vectors, and those are right: *cat* with *dog* and *horse*, *truck* with *van* and *car*. **Two very different methods, counting and learning, arrive at the same map.** In 2014 two researchers proved that it is no coincidence: deep down, word2vec is factorising a table of PMI.

### Step 7: searching by meaning

To finish, a miniature search engine. The vector of a sentence is the mean of the vectors of its words, with rare words weighing more: *the* appears almost everywhere and does not help to tell anything apart. The weight is the logarithm of how rare a word is.

```python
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
```
```text
'noisy van burns fuel': best is 'the truck stops at the garage' (0.44)
   words in common with each document: [0, 0, 0, 0]
'golden crown': best is 'the queen sits on the throne' (0.82)
   words in common with each document: [0, 0, 0, 0]
```

Look at the second line of each result: **zero words in common with every document**. A keyword search would have found nothing. Yet "noisy van burns fuel" reaches the sentence about the truck at the garage, and "golden crown" the queen on the throne. It is the password problem we started from, solved with a mean and a dot product.

Look at the scores too: 0.44 in one case and 0.82 in the other, and both are the best answer. The number alone says almost nothing; the order is what counts.

Run it: `python learn.py run 30`.

## In production

### Using a ready-made model

For a product you do not train embeddings from scratch: you take a ready-made model. With the `sentence-transformers` library:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-small")
docs = model.encode(["passage: Resetting your login credentials",
                     "passage: Tracking a delivery"], normalize_embeddings=True)
query = model.encode(["query: how do I change my password"], normalize_embeddings=True)
print(query @ docs.T)
```

Notice the prefixes `query:` and `passage:`. This model was trained like this, telling questions apart from documents: without prefixes it works worse, and it does not warn you. Always read the model's page.

### How to choose a model

| What to check | Why |
|---|---|
| **Languages** | an English-only model gives mediocre results on Italian without telling you |
| **Maximum length** | text beyond the limit (often 512 tokens) is silently ignored |
| **Size of the vectors** | 1,024 numbers for 10 million documents are about 40 GB in float32 |
| **Prefixes and instructions** | they change from model to model and affect the results |
| **Results on your data** | public leaderboards use texts that differ from yours |

The last row is the most important. Prepare 50 pairs *question, right document* from your own data and measure how often the right document is among the first five results. An afternoon of work, worth more than any leaderboard.

### Searching millions of vectors

Comparing the question with every document is perfectly fine up to a few hundred thousand vectors: it is a single matrix product. Beyond that people use **approximate** indexes, such as HNSW, which link vectors in a network of neighbours and visit only a small part of it. They are extremely fast, but every now and then they miss a result. Vector databases (pgvector, Qdrant and the like) do this job.

### Embeddings inside an LLM

In an LLM the embedding table is simply the first layer: a matrix with one row per token. The token with id 391 takes row 391. At the start the numbers are random, and training corrects them along with all the other weights. In PyTorch you write `nn.Embedding(vocabulary, size)`, and in two lessons you will use it in your own GPT.

There is an important difference, though. Here each word has **a single vector**. But *bank* is both the place where you keep money and the side of a river. A fixed vector can only average the two meanings. Solving this problem takes attention, which is the next lesson.

## Where it breaks

**Expecting it to understand opposites.** "I like this product" and "I do not like this product" are extremely close: same topic, almost the same words. To tell a yes from a no use a classifier or an LLM, not distance.

**Text cut off in silence.** You give the model a ten-page document and it reads one. No error, no warning: nine pages simply can never be found. Documents have to be split into parts, and we devote a whole lesson to it.

**Copying a threshold from a tutorial.** "If the similarity is above 0.8 it is relevant" holds, perhaps, for the author's model. Some models give 0.7 even to texts that have nothing to do with each other. Choose the threshold on your own data.

**Searching for codes and proper names.** "Error E-4071" and "Error E-4072" are the same thing to an embedding. Here good old keyword search wins; in fact the best systems use both.

**Mixing vectors from different models.** They may even have the same length, so the code runs and returns results. Meaningless ones. Store next to each vector the name and version of the model that created it.

**Forgetting that embeddings inherit prejudice.** If in the texts "nurse" is always near "she" and "engineer" near "he", the same link ends up in the vectors. Bear it in mind if you use them for decisions about people.

## Key terms

| Term | What it means |
|---|---|
| **Embedding** | a vector representing a word, a sentence or an image, where closeness means similar meaning |
| **One-hot** | a vector of zeros with a single 1, in the word's position |
| **Dense vector** | a short vector in which every number carries information |
| **Context** | the words around the one we are interested in |
| **Co-occurrence** | the fact that two words appear near each other; it can be counted |
| **PMI / PPMI** | how much two words go together beyond chance / the same thing, without negative values |
| **word2vec** | a method that learns embeddings by telling real pairs from made-up ones |
| **Negative sample** | a made-up pair, used as an example of what does not go together |
| **Contrastive training** | training that pulls the right pairs together and pushes the others apart |
| **Cosine similarity** | the cosine of the angle between two vectors: 1 if they point the same way |
| **Semantic search** | search based on meaning rather than on exact words |
| **Approximate index** | a structure that finds the nearest vectors without checking them all |

## Exercise: Search that does not repeat itself

You search "how do I ask for a refund" and get five almost identical versions of the same article. They are all relevant, but the last four add nothing.

First write the ordinary search from the lesson, taking care of vectors that are all zeros. Then **maximal marginal relevance** (MMR), which chooses results one at a time and at each choice gives every document a score:

$$
\text{score} = \lambda \cdot \text{similarity to the question} - (1 - \lambda) \cdot \text{similarity to the closest one already chosen}
$$

$\lambda$ (`trade_off` in the code) goes from 0 to 1. With 1 only relevance counts, and we are back to ordinary search. The lower it is, the more results that differ from the previous ones are rewarded.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 30
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

**1. A PMI by hand.** A text contains 1,000 word pairs. *coffee* is in 50, *cup* in 40, and they appear together in 16. Compute the PMI.
*Hint:* how many times would you see them together by pure chance? Divide 16 by that number, then take the base-2 logarithm.

**2. How wide is the window?** Repeat Steps 2-4 with a window of one word per side, then four. How do the neighbours of *king* change?
*Hint:* with a narrow window the immediate neighbours count, and **interchangeable** words are rewarded. With a wide one the topic counts.

**3. A word with two meanings.** Add to the text the word `bat`, both in animal sentences and in sport sentences that you write yourself. Where does its vector end up?
*Hint:* compare it with *cat* and with the sport words. Keep the result in mind for the next lesson.

**4. A real search.** Collect 100 frequently asked questions from a site you know and build a search with a `sentence-transformers` model. Write 30 questions using different words from the site and, for each, the expected answer.
*Hint:* add a comparison with a search that counts words in common. If you do not beat it, something is wrong.

**Done when** you can say in how many of the 30 questions the right answer is among the first three, with embeddings and with keywords, and you have looked at the wrong ones one by one.

## Check your understanding

**1. Why is giving each word a one-hot vector not enough?**

- **A.** It takes little space
- **B.** All words come out equally different from each other
- **C.** It cannot be multiplied

<details>
<summary>Answer</summary>

**B.** The dot product between two different one-hot vectors is always zero: cat is as far from dog as it is from truck.

</details>

**2. Where does an embedding get its meaning from?**

- **A.** From the contexts the word appears in
- **B.** From a hand-written dictionary
- **C.** From the length of the word

<details>
<summary>Answer</summary>

**A.** Words used in the same contexts get similar vectors. Nobody writes down anywhere what they mean.

</details>

**3. The PMI between two words is 3. What does it mean?**

- **A.** They appear together 3 times
- **B.** They appear together 8 times more often than they would by chance
- **C.** They are 3 words apart

<details>
<summary>Answer</summary>

**B.** PMI is a base-2 logarithm: 3 means 2 to the power of 3, that is 8 times what pure chance would give.

</details>

**4. You switched to another embedding model. What do you do with the vectors already stored?**

- **A.** Keep them: vectors are universal
- **B.** Recompute them all with the new model
- **C.** Normalise them and they are fine

<details>
<summary>Answer</summary>

**B.** Each model builds a space of its own. Comparing vectors from different models is like using the coordinates of one map on another.

</details>

**5. "Raise the price" and "cut the price" come out very close. Why?**

- **A.** They appear in almost identical contexts
- **B.** Because of a bug
- **C.** They have the same number of letters

<details>
<summary>Answer</summary>

**A.** An embedding captures the topic of a sentence well, and much less whether it says one thing or its opposite.

</details>

## Go deeper

- [Efficient Estimation of Word Representations in Vector Space (word2vec)](https://arxiv.org/abs/1301.3781)
- [Jay Alammar: The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/)
- [Sentence Transformers documentation](https://www.sbert.net/)

---

[← 29. Convolutional and recurrent networks: images, signals, sequences](../29-cnn-rnn/README.md) &nbsp;·&nbsp; [31. Attention: how words influence each other →](../31-attention/README.md)
