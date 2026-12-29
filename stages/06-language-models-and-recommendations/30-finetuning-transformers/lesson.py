"""Fine-tuning a transformer with Hugging Face

You have 40 labelled messages and five categories. Starting from scratch a model gets 39 out of 100 right, starting from one that has already read thousands of texts it gets to 96. You build the whole path, then redo it with Hugging Face.
https://futureintelligence.space/academy/paths/ml-engineer/finetuning-transformers
"""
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

for lr in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
    a = [run("fine-tuning", lr, s) for s in range(3)]
    print(f"learning rate {lr:<7} {np.mean(a):.0%}")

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
