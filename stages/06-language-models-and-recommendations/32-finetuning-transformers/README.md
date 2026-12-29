[ML Engineer from scratch](../../../README.md) / [Language models and recommendations](../README.md)

# Fine-tuning a transformer with Hugging Face

You have 40 labelled messages and five categories. Starting from scratch a model gets 39 out of 100 right, starting from one that has already read thousands of texts it gets to 96. You build the whole path, then redo it with Hugging Face.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/32-finetuning-transformers/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/finetuning-transformers)

## Why you need it

An online shop receives hundreds of messages a day. Somebody has to sort them: deliveries, refunds, broken products, account problems, invoices. You want a model to do it, and to teach it you have labelled 40 messages by hand. Then you got tired.

Forty examples are very few. A model that starts from scratch has to discover by itself that "parcel" and "courier" have to do with deliveries, and many words do not even appear in your 40 messages.

But those things do not depend on your shop. They are learned by reading any text, without labels. This is the idea of **fine-tuning**: you take a model that has already read a great deal and adapt it to your task with few examples. It is how almost all text classification problems are tackled today.

In this lesson you do everything on a small scale: you split the words, build a transformer, make it read, adapt it. Then you do the same with **Hugging Face**, the library you find in very many job ads, where it becomes about twenty lines. And you find out when a much simpler method is enough.

## How it works

### From words to numbers

A model works with numbers, so every word must have one. Giving a number to every existing word does not work: there are too many, and new ones appear all the time. So **pieces of words** are used, called **tokens**.

![Two words split into tokens](figures/pieces.en.svg)

*With a few tens of thousands of pieces you can write any word.*

The program that splits the text is the **tokenizer**. The one you build, **WordPiece**, takes the longest piece it knows each time. If a model was trained with a certain tokenizer you must always use that one: with another, the same numbers would mean other words.

Then there are some special tokens. `[CLS]` stands at the beginning and will serve to sum up the whole text; `[SEP]` marks the end.

### Texts of different lengths

The model processes several texts together, in a rectangular table. Shorter texts are filled with `[PAD]`, a token that means nothing. This is called **padding**.

![Three texts brought to the same length](figures/padding.en.svg)

*The mask tells the model which cells to ignore.*

If you fill up to the longest text **in the group**, and not in the whole dataset, you waste less computation. That is **dynamic padding**. Putting texts of similar length together saves even more.

### A transformer block

In the lesson on attention you saw the heart of the mechanism: each word looks at the others and takes the useful information. A **transformer** is a stack of blocks, each with two parts.

![A transformer block](figures/block.en.svg)

*Attention mixes the words, the small network processes each one on its own.*

Around the two parts there are two devices that make training stable. The **residual connection** adds the input to the output, $x + f(x)$, so each block only has to learn a correction. **Layer norm** brings the numbers of each vector back to a similar scale.

In the end each word has a vector that depends on the context: "bank" near "money" and "bank" near "river" have different vectors. A model like this, which reads the whole text at once, is called an **encoder**. The most famous is **BERT**, from 2018.

### Learning to read, without labels

How do you teach a language without labels? You cover some words and ask for them to be guessed.

![The model guesses the covered word](figures/masked.en.svg)

*This is your model, after a minute of training.*

It is called **masked language modelling**, and it is an example of **self-supervised learning**: the right answer is already in the text, with nobody having to write a label. The loss is the cross-entropy you know, computed only on the covered words:

$$
L = -\frac{1}{|M|}\sum_{i \in M} \log P(\text{word}_i \mid \text{covered text})
$$

$M$ is the set of covered positions, about 15%, and $|M|$ how many there are. The vertical bar reads "knowing". If the model gives the right word 4%, that position contributes $-\log 0.04 = 3.2$.

The labels are the words themselves, so texts can be found for free and in huge amounts. This phase is **pretraining**.

### Changing the head

After pretraining you take off the last piece, the one that guessed the words, and put on a new one that chooses among your categories. We call it the **head**.

![From pretraining to fine-tuning](figures/heads.en.svg)

*The encoder is copied with everything it has learned.*

The head is a simple linear layer that reads the vector of `[CLS]`. At that point you can choose:

- **train only the head**, keeping the encoder still. Quick, and hard to spoil;
- **train everything**, with very small steps. It gives more, if the examples are not extremely few.

### Small steps, and a gentle start

The model already starts from a good point: with large steps it forgets what it knows. This is called **catastrophic forgetting**. With real models learning rates between $10^{-5}$ and $5 \cdot 10^{-5}$ are used, a hundred times smaller than those used when starting from scratch.

![The learning rate during training](figures/schedule.en.svg)

*The warmup from the optimisation lesson, more useful here than ever.*

At the start the head is random, gets everything wrong and sends strong corrections. With **warmup** the learning rate grows over the first steps, and the encoder is not swept away.

## Build it

### Step 1: a tokenizer

The two hash signs mark the pieces that attach to the previous one.

```python
import copy, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

pieces = {"un", "believ", "refund", "deliver", "pack", "the", "is", "late",
          "##believ", "##able", "##ed", "##ing", "##age", "##y"}

def wordpiece(word):                                        # always the longest piece that fits
    out, start = [], 0
    while start < len(word):
        for end in range(len(word), start, -1):
            piece = ("##" if start else "") + word[start:end]
            if piece in pieces:
                out.append(piece)
                start = end
                break
        else:
            return ["[UNK]"]                                # no piece fits: unknown word
    return out

for text in ("the delivery is late", "unbelievable refund", "the package is xyz"):
    middle = [p for w in text.split() for p in wordpiece(w)]
    print(["[CLS]", *middle, "[SEP]"])
```
```text
['[CLS]', 'the', 'deliver', '##y', 'is', 'late', '[SEP]']
['[CLS]', 'un', '##believ', '##able', 'refund', '[SEP]']
['[CLS]', 'the', 'pack', '##age', 'is', '[UNK]', '[SEP]']
```

"delivery" becomes `deliver` + `##y`, "unbelievable" splits into three. "xyz" cannot be composed with the pieces we have and becomes `[UNK]`, unknown. Real tokenizers also contain the single letters, so `[UNK]` rarely appears.

### Step 2: messages and padding

We invent a tiny language: five topics with their words, common words and some noise. A message may also contain words from other topics, as really happens. For simplicity here each word is a token.

```python
topics = {
    "delivery": "parcel courier shipped tracking depot doorstep dispatch van arrived route driver",
    "refund": "refund return money reimbursed voucher exchange cancel credited withdraw sum repay",
    "damage": "broken cracked scratched dented torn leaking faulty shattered bent loose burnt",
    "account": "password login email profile locked username settings verification code access",
    "invoice": "invoice receipt vat billing tax statement company document copy amount fiscal"}
topics = {k: v.split() for k, v in topics.items()}
common = ("the my is not i a it was still please help why today yesterday week since hello thanks "
          "you can this order me again now with for very").split()
names = list(topics)
words = ["[PAD]", "[MASK]", "[CLS]"] + sorted({w for v in topics.values() for w in v} | set(common))
index = {w: i for i, w in enumerate(words)}
rng = np.random.default_rng(0)

def message(topic):                                         # a few words on the topic, then noise
    others = [w for t in names if t != topic for w in topics[t]]
    w = [*rng.choice(topics[topic], rng.integers(2, 5)), *rng.choice(common, rng.integers(3, 12)),
         *rng.choice(others, rng.integers(0, 3))]
    rng.shuffle(w)
    return ["[CLS]", *w]

def make(n):
    y = rng.integers(0, len(names), n)
    return [message(names[t]) for t in y], torch.tensor(y)

def batch(texts):                                           # same length for all: fill with [PAD]
    longest = max(map(len, texts))
    ids = torch.tensor([[index[w] for w in t] + [0] * (longest - len(t)) for t in texts])
    return ids, ids != 0                                    # the mask says which ones are real

corpus, _ = make(20_000)                                    # messages nobody has labelled
ids, mask = batch(corpus[2:5])
print(" ".join(corpus[4]))
print(ids[:, :14].numpy())
print("real words:", mask.sum(1).tolist(), " out of", ids.shape[1])
lengths = [len(t) for t in corpus[:3200]]
size = lambda ls: sum(max(ls[i:i + 32]) * 32 for i in range(0, len(ls), 32))
print(f"wasted on [PAD]: as they come {1 - sum(lengths) / size(lengths):.0%}, "
      f"similar lengths together {1 - sum(lengths) / size(sorted(lengths)):.0%}")
```
```text
[CLS] it please refund why withdraw a order can it
[[ 2 66 84 68 10 11 12 44 39 63 10 60 32 11]
 [ 2 63 84 64 49 27 13 49 49  0  0  0  0  0]
 [ 2 36 49 52 80 82  3 46 12 36  0  0  0  0]]
real words: [14, 9, 10]  out of 14
wasted on [PAD]: as they come 30%, similar lengths together 0%
```

The messages have no grammar: only which words go together matters. The first number of each row is always 2, that is `[CLS]`; the zeros at the end are the `[PAD]`s.

Taking the messages as they come, in groups of 32, 30% of the computation is wasted on `[PAD]`. Grouping them by length makes the waste disappear.

### Step 3: the encoder

`Block` is the drawing from before: attention, small network, two layer norms and the two residual sums. `key_padding_mask` wants the list of positions to **ignore**, so the mask is inverted with `~`.

```python
class Block(nn.Module):
    """Attention lets the words talk, then a small network works on each one."""
    def __init__(self, dim, heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.network = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
    def forward(self, x, mask):
        h = self.norm1(x)
        x = x + self.attention(h, h, h, key_padding_mask=~mask, need_weights=False)[0]
        return x + self.network(self.norm2(x))

class Encoder(nn.Module):
    def __init__(self, dim=48, layers=2, longest=24):
        super().__init__()
        self.words, self.places = nn.Embedding(len(words), dim), nn.Embedding(longest, dim)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
    def forward(self, ids, mask):
        x = self.words(ids) + self.places(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)                                 # one vector per word

torch.manual_seed(0)
encoder = Encoder()
print("output:", tuple(encoder(ids, mask).shape), "  numbers to learn:",
      f"{sum(p.numel() for p in encoder.parameters()):,}")
```
```text
output: (3, 14, 48)   numbers to learn: 61,872
```

Three messages, 14 positions, a vector of 48 numbers for each. The model has about 62,000 parameters; BERT has 110 million, with the same structure.

### Step 4: pretraining

We cover 15% of the words of 20,000 messages **without labels**. The value `-100` tells PyTorch not to compute the loss at that position.

```python
def hide(ids, mask, share=.15):
    """Covers some words. The target is the hidden word, -100 where there is nothing to guess."""
    pick = (torch.rand(ids.shape) < share) & mask & (ids != index["[CLS]"])
    return ids.masked_fill(pick, index["[MASK]"]), ids.masked_fill(~pick, -100)

guess = nn.Linear(48, len(words))
opt = torch.optim.AdamW([*encoder.parameters(), *guess.parameters()], lr=2e-3)
for step in range(1501):
    ids, mask = batch([corpus[i] for i in torch.randint(0, len(corpus), (128,))])
    covered, target = hide(ids, mask)
    loss = F.cross_entropy(guess(encoder(covered, mask)).flatten(0, 1), target.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 100, 500, 1500):
        print(f"step {step:4}  loss {loss.item():.2f}")

text = "[CLS] the parcel [MASK] is still with the courier".split()
with torch.no_grad():
    p = guess(encoder(*batch([text])))[0, 3].softmax(-1)
print("hidden word:", [words[i] for i in p.topk(6).indices])
```
```text
step    0  loss 4.52
step  100  loss 4.28
step  500  loss 4.11
step 1500  loss 4.03
hidden word: ['tracking', 'parcel', 'shipped', 'dispatch', 'depot', 'van']
```

The loss starts at 4.5, the value of random guessing, and goes down to 4.0. It looks like little, but it cannot go much lower: knowing that the topic is deliveries does not say *which* of the delivery words is the covered one.

What matters is the last line. The six most likely answers are all about deliveries. Nobody ever told the model that this topic exists.

### Step 5: 40 examples, three roads

Now the labels. We compare training from scratch, training the head only and training the whole model, each with three seeds.

```python
class Classifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder, self.head = encoder, nn.Linear(48, len(names))
    def forward(self, ids, mask):
        return self.head(self.encoder(ids, mask)[:, 0])     # the vector of [CLS] sums up the text

def train(model, texts, y, lr, steps=150, warmup=15):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    plan = lambda s: min((s + 1) / warmup, (steps - s) / (steps - warmup))       # up, then down
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, plan)
    for _ in range(steps):
        b = torch.randint(0, len(texts), (32,))
        loss = F.cross_entropy(model(*batch([texts[i] for i in b])), y[b])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); schedule.step()
    return model

def accuracy(model, texts, y):
    with torch.no_grad():
        return (model(*batch(texts)).argmax(1) == y).float().mean().item()

exam, exam_y = make(2000)
few, few_y = make(40)                                       # 40 labelled messages, no more
def run(kind, lr, seed):
    torch.manual_seed(seed)
    model = Classifier(Encoder() if kind == "from scratch" else copy.deepcopy(encoder))
    if kind == "head only":
        model.encoder.requires_grad_(False)
    return accuracy(train(model, few, few_y, lr), exam, exam_y)

for kind, lr in (("from scratch", 1e-3), ("head only", 1e-2), ("fine-tuning", 1e-3)):
    a = [run(kind, lr, s) for s in range(3)]
    print(f"{kind:13} {np.mean(a):.1%}   (three seeds: {', '.join(f'{v:.0%}' for v in a)})")
```
```text
from scratch  39.0%   (three seeds: 43%, 41%, 33%)
head only     96.1%   (three seeds: 96%, 96%, 96%)
fine-tuning   88.5%   (three seeds: 87%, 92%, 86%)
```

![Accuracy with 40 labelled messages](figures/results.en.svg)

*Accuracy on 2,000 new messages. Random guessing would give 20%.*

From scratch the model gets 39% of the messages right. With the same code and the same 40 examples, but starting from the pretrained encoder, it reaches 96%.

Training only the head beats updating everything here, 96% against 88%. With eight examples per category the encoder starts to learn by heart. When the examples are more numerous or the task is far from what the model has read, full fine-tuning usually wins.

### Step 6: how large is the step

Same model and same data. Only the learning rate changes.

```python
for lr in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
    a = [run("fine-tuning", lr, s) for s in range(3)]
    print(f"learning rate {lr:<7} {np.mean(a):.0%}")
```
```text
learning rate 1e-05   25%
learning rate 0.0001  66%
learning rate 0.001   88%
learning rate 0.01    84%
learning rate 0.1     52%
```

Too small, and in 150 steps the model has no time to learn. Too large, and it forgets: at 0.1 it stops at 52%.

For such a small model the right value is 0.001. For BERT and the like it is about 0.00002. If you can try only one parameter, try this one.

### Step 7: what if you counted the words?

Before celebrating, a comparison with a method fifty years old. **TF-IDF** describes a text with one number for each word: high if the word appears in that text and is rare in the others.

$$
\text{weight}(w) = \text{tf}(w) \times \log \frac{N}{n_w}
$$

$\text{tf}(w)$ is how many times the word $w$ appears in the text, $N$ the number of texts, $n_w$ how many of them contain it. Out of 1,000 messages, "refund" appears in 20 and weighs $\log 50 = 3.9$; "for" appears in 900 and weighs $0.1$. (scikit-learn uses a small variant of this formula.) On top we put a logistic regression.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

join = lambda texts: [" ".join(t[1:]) for t in texts]
pool, pool_y = make(4000)
curve = []
for n in (20, 40, 100, 400, 4000):
    simple = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10, max_iter=1000))
    simple.fit(join(pool[:n]), pool_y[:n])
    a = simple.score(join(exam), exam_y)
    torch.manual_seed(0)
    model = train(Classifier(copy.deepcopy(encoder)), pool[:n], pool_y[:n], 1e-3)
    curve.append((a, accuracy(model, exam, exam_y)))
    print(f"{n:4} labelled messages:  word counting {a:.1%}   fine-tuning {curve[-1][1]:.1%}")
```
```text
  20 labelled messages:  word counting 47.2%   fine-tuning 86.9%
  40 labelled messages:  word counting 65.5%   fine-tuning 87.2%
 100 labelled messages:  word counting 91.7%   fine-tuning 93.9%
 400 labelled messages:  word counting 97.7%   fine-tuning 97.4%
4000 labelled messages:  word counting 98.4%   fine-tuning 97.9%
```

![Word counting and fine-tuning](figures/labels.en.svg)

*Pretraining is worth a great deal when labels are few.*

With 20 messages fine-tuning wins 87% to 47%: the simple method can know nothing about words it has not seen. With 400 they are level. With 4,000 counting is slightly ahead, it trains in an instant and runs on any computer.

On real texts the transformer keeps an advantage even with a lot of data, because there the order and the context matter: "it is not broken" and "it is broken, is it not?" have almost the same words. How large that advantage is, you only find out by measuring it.

Run it: `python learn.py run 32`.

## In production

### The same path with Hugging Face

**Hugging Face** is a public archive of already trained models, with the Python libraries to use them. Every piece you built has its equivalent. The code expects two CSV files with the columns `text` and `label`, where `label` is a number from 0 to 4.

```python
import numpy as np
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainingArguments)

NAME = "FacebookAI/xlm-roberta-base"                        # reads about a hundred languages
LABELS = ["delivery", "refund", "damage", "account", "invoice"]
data = load_dataset("csv", data_files={"train": "train.csv", "test": "test.csv"})

tokenizer = AutoTokenizer.from_pretrained(NAME)             # step 1
data = data.map(lambda rows: tokenizer(rows["text"], truncation=True, max_length=256),
                batched=True)

model = AutoModelForSequenceClassification.from_pretrained(     # pretrained encoder, new head
    NAME, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
    label2id={n: i for i, n in enumerate(LABELS)})

def metrics(result):
    guess = np.argmax(result.predictions, axis=1)
    return {"f1": f1_score(result.label_ids, guess, average="macro")}

args = TrainingArguments(
    output_dir="tickets", learning_rate=2e-5, num_train_epochs=3, warmup_steps=0.1,
    per_device_train_batch_size=16, weight_decay=0.01, eval_strategy="epoch",
    save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="f1")

trainer = Trainer(model=model, args=args, train_dataset=data["train"],
                  eval_dataset=data["test"], processing_class=tokenizer, compute_metrics=metrics)
trainer.train()
trainer.save_model("tickets/final")
```

`Trainer` does the dynamic padding by itself, because you gave it the tokenizer. `warmup_steps=0.1` means: warmup during the first 10% of the steps. **Macro F1** is the average of the categories' F1 scores, so even the rarest counts as much as the others.

At the first start a warning appears: some weights were initialised at random. That is normal, it is the new head.

`load_best_model_at_end` chooses the best epoch by looking at the test file. For an honest number keep a third file aside, which no choice has ever seen.

Then the model is used like this:

```python
from transformers import pipeline

sort = pipeline("text-classification", model="tickets/final")
print(sort("Il pacco risulta consegnato ma non è mai arrivato"))   # [{'label': ..., 'score': ...}]
```

### Which model to choose

| Situation | Where to start |
|---|---|
| Messages in several languages | A multilingual model, such as XLM-RoBERTa |
| A single language other than English | A BERT for that language, found on Hugging Face by language |
| English only | DistilBERT if speed matters, a recent encoder if quality matters |
| Fewer than 100 examples | Encoder kept still and head trained, or SetFit |
| Labels that change often | An LLM with a prompt, with no training at all |

Before downloading a model read its **model card**, the sheet that says which texts it was trained on, its limits and its licence. Some licences forbid commercial use.

**SetFit** is made for cases with few examples: it compares them in pairs, "same category or not?", and so gets hundreds of training examples out of 40 messages.

### What it costs to run

A BERT has about 110 million numbers, roughly 440 MB; XLM-RoBERTa, which has to know a hundred languages, is over a gigabyte. On an ordinary CPU a short message usually takes a few tens of milliseconds, and for sorting mail that is enough. If it is not, there are smaller models such as DistilBERT, quantisation and processing in groups.

Compared with asking an LLM, a small model costs much less per message, always answers with one of your categories and can stay on your servers. An LLM can be used straight away, without labels. A frequent combination is to have the LLM label a first group of messages, check them by hand and then train the small model.

### From encoders to LLMs

An **LLM** (*large language model*), like those behind the chat assistants you use, is made of the same blocks. What changes is the pretraining task: instead of guessing covered words, it guesses **the next word**, with the causal mask of the lesson on attention preventing it from looking ahead. A model like this is called a **decoder**, and one word after another it can write whole texts.

The text you send it is called a **prompt**. For many tasks writing it well is enough and no training is needed. When that is not enough you can fine-tune an LLM too, but with billions of parameters updating everything is too expensive: in the lesson on LoRA you will see how to get by with 0.4%.

### Long texts

Most of these models read at most 512 tokens, about a page. The rest is cut off silently. For a contract you can split the text into parts, classify them one by one and combine the results, or choose a recent encoder that accepts longer texts.

## Where it breaks

**Skipping the baseline.** TF-IDF with a logistic regression takes ten minutes. If it gets within two points of the transformer, you may already be done.

**Using another model's tokenizer.** It gives no errors: the numbers are valid, but point to other words. The result is a model that looks stupid. Always load tokenizer and model with the same name.

**A learning rate for training from scratch.** With 0.001 a real BERT forgets everything in the first steps, and the loss stays flat. Start from 2e-5.

**Cleaning the text too much.** Removing capitals, punctuation and articles helped the old methods. A transformer learned from normal texts and needs those things.

**Trusting a single training run.** With few examples the result depends on the seed: from scratch, the three attempts range from 33% to 43%. Repeat and report the average.

**Duplicate messages in training and test.** Automatic replies and forwarded messages repeat themselves. If the same sentence is on both sides, the test is distorted: remove duplicates before splitting.

## Key terms

| Term | What it means |
|---|---|
| Token | A piece of text with its number: a word or a part of one |
| Tokenizer | The program that splits text into tokens |
| Padding | Filling short texts so that all have the same length |
| Encoder | A transformer that reads the whole text and gives a vector per token |
| Residual connection | Adding a block's input to its output |
| Layer norm | Bringing the numbers of a vector back to a common scale |
| Pretraining | The first training, on very many texts without labels |
| Masked language modelling | Learning by guessing the covered words |
| Fine-tuning | Adapting an already trained model to your task |
| Head | The last layer, the one that gives the answer |
| Catastrophic forgetting | Losing what you knew by learning something else |
| TF-IDF | One number per word: high if it is frequent here and rare elsewhere |

## Exercise: Preparing texts for a transformer

Four functions that usually stay hidden inside Hugging Face. Python and NumPy are enough.

- **`tokenize`** splits the text into pieces, with `[CLS]` at the beginning and `[SEP]` at the end. *Hint: if a word gets stuck halfway, throw away the pieces already found too and put a single `[UNK]`. When you cut a long text, leave room for the two special tokens.*
- **`pad`** brings all the texts to the same length and creates the mask. *Hint: the right length is that of the longest text in the group.*
- **`hide`** covers the words with the rule used for BERT: 80% `[MASK]`, 10% a random word, 10% no change. *Hint: draw a second random number to decide among the three cases. The target is there also for the words left as they were.*
- **`mean_vector`** sums up each text with the average of its tokens' vectors. *Hint: divide by the number of real tokens, not by the length of the row.*

Why that 10% left the same? So the model cannot assume that every visible word is the right one.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 32
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** With the pieces `play`, `##ed`, `##ing`, `##ful`, `##ly`, `##ground` split "played", "playfully" and "playground". Which one ends up as `[UNK]` if you remove `##ful`? *Hint: each time take the longest piece that matches.*
2. **How much pretraining.** Repeat step 4 with 0, 200, 500 and 1,500 steps and each time measure the head only on 40 examples. *Hint: put the training in a function that returns a new encoder.*
3. **Unfreezing halfway.** Keep the embeddings and the first block still, train the second one and the head. Is it between the two results of step 5? *Hint: `requires_grad_(False)` works on a single block too.*
4. **Real data.** Look on Hugging Face for a dataset of reviews in your language, take 200 of them and compare TF-IDF with a pretrained model, with three seeds each. *Hint: without a GPU use a small model, short texts and a single epoch.*

**Done when** you have a table with the baseline, the transformer and the variation between seeds, and from that table you can say whether the large model pays for itself.

## Check your understanding

**1. What is pretraining for?**

- **A.** To learn the categories of your problem
- **B.** To learn how words are used, from texts without labels
- **C.** To compress the model

<details>
<summary>Answer</summary>

**B.** By guessing the covered words the model learns which words go together. The categories come later, with few examples.

</details>

**2. What does the attention mask do with [PAD]s?**

- **A.** It makes the real words not look at them
- **B.** It deletes them from the table
- **C.** It replaces them with random words

<details>
<summary>Answer</summary>

**A.** [PAD]s only serve to give all texts the same length. Without a mask they would enter the averages and spoil the vectors.

</details>

**3. You have 40 examples and a pretrained model. What do you try first?**

- **A.** Starting from scratch with a bigger model
- **B.** Training only the head and keeping the rest still
- **C.** A very high learning rate to be quicker

<details>
<summary>Answer</summary>

**B.** With so few examples updating everything risks spoiling what the model already knows. In the lesson: 96% against 88%.

</details>

**4. Why does the learning rate start small and grow for the first steps in fine-tuning?**

- **A.** To save memory
- **B.** Because GPUs need to warm up
- **C.** Because at the start the head is random and would send the model corrections that are wrong and strong

<details>
<summary>Answer</summary>

**C.** Warmup gives the head time to become sensible before really touching the rest of the model.

</details>

**5. You have 4,000 labelled messages and very clear keywords. What do you expect?**

- **A.** That counting words does almost as well as a transformer
- **B.** That the transformer is always much better
- **C.** That neither of them works

<details>
<summary>Answer</summary>

**A.** In the lesson, with 4,000 examples the simple method reaches 98.4% and fine-tuning 97.9%. Always try it first.

</details>

## Go deeper

- [Hugging Face: Text classification](https://huggingface.co/docs/transformers/tasks/sequence_classification)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [SetFit: few-shot learning](https://huggingface.co/docs/setfit/index)

---

[← 31. Attention: how words influence each other](../../05-deep-learning-basics/31-attention/README.md) &nbsp;·&nbsp; [33. Learning with few labelled data →](../33-few-labels/README.md)
