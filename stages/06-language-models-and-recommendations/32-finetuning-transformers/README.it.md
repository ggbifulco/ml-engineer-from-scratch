[ML Engineer from scratch](../../../README.it.md) / [Modelli di linguaggio e raccomandazioni](../README.it.md)

# Fine-tuning di un transformer con Hugging Face

Hai 40 messaggi etichettati e cinque categorie. Partendo da zero un modello ne azzecca 39 su 100, partendo da uno che ha già letto migliaia di testi arriva a 96. Costruisci tutto il percorso, poi lo rifai con Hugging Face.

[English](README.md) · Italiano &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/32-finetuning-transformers/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/finetuning-transformers)

## A cosa serve

Un negozio online riceve centinaia di messaggi al giorno. Qualcuno deve smistarli: spedizioni, rimborsi, prodotti rotti, problemi con l'account, fatture. Vuoi farlo fare a un modello, e per insegnarglielo hai etichettato a mano 40 messaggi. Poi ti sei stancato.

Quaranta esempi sono pochissimi. Un modello che parte da zero deve scoprire da solo che "pacco" e "corriere" c'entrano con le spedizioni, e molte parole nei tuoi 40 messaggi non compaiono neppure.

Però quelle cose non dipendono dal tuo negozio. Si imparano leggendo testi qualsiasi, senza etichette. L'idea del **fine-tuning** è questa: prendi un modello che ha già letto moltissimo e lo adatti al tuo compito con pochi esempi. È il modo in cui oggi si affrontano quasi tutti i problemi di classificazione di testi.

In questa lezione fai tutto in piccolo: spezzi le parole, costruisci un transformer, lo fai leggere, lo adatti. Poi rifai lo stesso con **Hugging Face**, la libreria che trovi in tantissimi annunci di lavoro, dove diventa una ventina di righe. E scopri quando un metodo molto più semplice basta.

## Come funziona

### Dalle parole ai numeri

Un modello lavora con i numeri, quindi ogni parola deve averne uno. Dare un numero a ogni parola esistente non funziona: sono troppe, e ne nascono di continuo. Si usano allora dei **pezzi di parola**, i **token**.

![Due parole divise in token](figures/pieces.it.svg)

*Con qualche decina di migliaia di pezzi si scrive qualsiasi parola.*

Il programma che divide il testo è il **tokenizer**. Quello che costruisci, **WordPiece**, prende ogni volta il pezzo più lungo che conosce. Se un modello è stato addestrato con un certo tokenizer devi usare sempre quello: con un altro, gli stessi numeri vorrebbero dire altre parole.

Ci sono poi dei token speciali. `[CLS]` sta all'inizio e servirà a riassumere tutto il testo; `[SEP]` segna la fine.

### Testi di lunghezza diversa

Il modello elabora più testi insieme, in una tabella rettangolare. I testi più corti si riempiono con `[PAD]`, un token che non significa niente. Si chiama **padding**.

![Tre testi portati alla stessa lunghezza](figures/padding.it.svg)

*La maschera dice al modello quali caselle ignorare.*

Se riempi fino al testo più lungo **del gruppo**, e non di tutto il dataset, sprechi meno calcoli. È il **dynamic padding**. Mettere insieme testi di lunghezza simile fa risparmiare ancora di più.

### Un blocco del transformer

Nella lezione sull'attention hai visto il cuore del meccanismo: ogni parola guarda le altre e ne prende le informazioni utili. Un **transformer** è una pila di blocchi, ognuno con due parti.

![Un blocco del transformer](figures/block.it.svg)

*L'attention mescola le parole, la piccola rete elabora ciascuna per conto suo.*

Attorno alle due parti ci sono due accorgimenti che rendono stabile il training. La **connessione residua** somma l'ingresso all'uscita, $x + f(x)$, così ogni blocco deve imparare solo una correzione. La **layer norm** riporta i numeri di ogni vettore su una scala simile.

Alla fine ogni parola ha un vettore che dipende dal contesto: "conto" vicino a "banca" e "conto" vicino a "ristorante" hanno vettori diversi. Un modello così, che legge tutto il testo insieme, si chiama **encoder**. Il più famoso è **BERT**, del 2018.

### Imparare a leggere, senza etichette

Come insegni una lingua senza etichette? Copri qualche parola e chiedi di indovinarla.

![Il modello indovina la parola coperta](figures/masked.it.svg)

*È il tuo modello, dopo un minuto di training. "The parcel ... is still with the courier": il pacco ... è ancora dal corriere.*

Si chiama **masked language modeling**, ed è un esempio di **self-supervised learning**: la risposta giusta sta già nel testo, senza che nessuno debba scrivere un'etichetta. La loss è la cross-entropy che conosci, calcolata solo sulle parole coperte:

$$
L = -\frac{1}{|M|}\sum_{i \in M} \log P(\text{parola}_i \mid \text{testo coperto})
$$

$M$ è l'insieme delle posizioni coperte, circa il 15%, e $|M|$ quante sono. La barra verticale si legge "sapendo". Se alla parola giusta il modello dà il 4%, quella posizione contribuisce con $-\log 0{,}04 = 3{,}2$.

Le etichette sono le parole stesse, quindi i testi si trovano gratis e in quantità enormi. Questa fase è il **pretraining**.

### Cambiare la testa

Dopo il pretraining togli l'ultimo pezzo, quello che indovinava le parole, e ne metti uno nuovo che sceglie tra le tue categorie. Lo chiamiamo **testa**.

![Dal pretraining al fine-tuning](figures/heads.it.svg)

*L'encoder si copia con tutto quello che ha imparato.*

La testa è un semplice strato lineare che legge il vettore di `[CLS]`. A quel punto puoi scegliere:

- **addestrare solo la testa**, tenendo fermo l'encoder. Veloce, e difficile da rovinare;
- **addestrare tutto**, con passi molto piccoli. Rende di più, se gli esempi non sono pochissimi.

### Passi piccoli, e una partenza dolce

Il modello parte già da un punto buono: con passi grandi dimentica quello che sa. Si parla di **catastrophic forgetting**. Con i modelli veri si usano learning rate tra $10^{-5}$ e $5 \cdot 10^{-5}$, cento volte più piccoli di quelli usati partendo da zero.

![Il learning rate durante il training](figures/schedule.it.svg)

*Il warmup della lezione sull'ottimizzazione, qui più utile che mai.*

All'inizio la testa è casuale, sbaglia tutto e manda correzioni forti. Con il **warmup** il learning rate cresce per i primi passi, e l'encoder non viene travolto.

## Scriviamo il codice

### Passo 1: un tokenizer

I due cancelletti segnano i pezzi che si attaccano a quello prima. I testi degli esempi sono in inglese, perché così il codice vale per tutti.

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

"delivery" diventa `deliver` + `##y`, "unbelievable" si divide in tre. "xyz" non si può comporre con i pezzi che abbiamo e diventa `[UNK]`, sconosciuto. I tokenizer veri contengono anche le singole lettere, quindi `[UNK]` compare di rado.

### Passo 2: messaggi e padding

Inventiamo una lingua minuscola: cinque argomenti con le loro parole, parole comuni e un po' di rumore. Un messaggio può contenere anche parole di altri argomenti, come succede davvero. Per semplicità qui ogni parola è un token.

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

I messaggi non hanno grammatica: conta solo quali parole stanno insieme. Il primo numero di ogni riga è sempre 2, cioè `[CLS]`; gli zeri in fondo sono i `[PAD]`.

Prendendo i messaggi come arrivano, a gruppi di 32, il 30% dei calcoli va sprecato in `[PAD]`. Raggruppandoli per lunghezza lo spreco sparisce.

### Passo 3: l'encoder

`Block` è il disegno di prima: attention, piccola rete, due layer norm e le due somme residue. `key_padding_mask` vuole l'elenco delle posizioni da **ignorare**, perciò la maschera si inverte con `~`.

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

Tre messaggi, 14 posizioni, un vettore di 48 numeri per ciascuna. Il modello ha circa 62.000 parametri; BERT ne ha 110 milioni, con la stessa struttura.

### Passo 4: il pretraining

Copriamo il 15% delle parole di 20.000 messaggi **senza etichette**. Il valore `-100` dice a PyTorch di non calcolare la loss in quella posizione.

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

La loss parte da 4,5, il valore di chi tira a caso, e scende a 4,0. Sembra poco, ma più in basso di tanto non si può andare: sapere che si parla di spedizioni non dice *quale* delle parole sulle spedizioni sia quella coperta.

Quello che conta è l'ultima riga. Le sei risposte più probabili riguardano tutte le spedizioni. Nessuno ha mai detto al modello che quell'argomento esiste.

### Passo 5: 40 esempi, tre strade

Ora le etichette. Confrontiamo il training da zero, quello della sola testa e quello di tutto il modello, ognuno con tre seed.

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

![Accuratezza con 40 messaggi etichettati](figures/results.it.svg)

*L'accuratezza su 2.000 messaggi nuovi. Tirando a caso si farebbe il 20%.*

Da zero il modello azzecca il 39% dei messaggi. Con lo stesso codice e gli stessi 40 esempi, ma partendo dall'encoder pre-addestrato, si arriva al 96%.

Addestrare solo la testa qui batte l'aggiornamento di tutto, 96% contro 88%. Con otto esempi per categoria l'encoder comincia a imparare a memoria. Quando gli esempi sono più numerosi o il compito è lontano da ciò che il modello ha letto, di solito vince il fine-tuning completo.

### Passo 6: quanto è grande il passo

Stesso modello e stessi dati. Cambia soltanto il learning rate.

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

Troppo piccolo, e in 150 passi il modello non fa in tempo a imparare. Troppo grande, e dimentica: a 0,1 si ferma al 52%.

Per un modello così piccolo il valore giusto è 0,001. Per BERT e simili è circa 0,00002. Se devi provare un solo parametro, prova questo.

### Passo 7: e se contassi le parole?

Prima di festeggiare, un confronto con un metodo di cinquant'anni fa. **TF-IDF** descrive un testo con un numero per ogni parola: alto se la parola compare in quel testo ed è rara negli altri.

$$
\text{peso}(w) = \text{tf}(w) \times \log \frac{N}{n_w}
$$

$\text{tf}(w)$ è quante volte la parola $w$ compare nel testo, $N$ il numero di testi, $n_w$ quanti di loro la contengono. Su 1.000 messaggi, "rimborso" compare in 20 e pesa $\log 50 = 3{,}9$; "per" compare in 900 e pesa $0{,}1$. (scikit-learn usa una piccola variante di questa formula.) Sopra ci mettiamo una regressione logistica.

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

![Conteggio di parole e fine-tuning](figures/labels.it.svg)

*Il pretraining vale moltissimo quando le etichette sono poche.*

Con 20 messaggi il fine-tuning vince 87% a 47%: il metodo semplice non può sapere niente delle parole che non ha visto. Con 400 sono pari. Con 4.000 il conteggio è leggermente avanti, si addestra in un istante e gira su qualsiasi computer.

Nei testi veri il transformer tiene un vantaggio anche con molti dati, perché lì contano l'ordine e il contesto: "non è rotto" e "è rotto, no?" hanno quasi le stesse parole. Quanto sia grande quel vantaggio lo scopri solo misurandolo.

Per eseguirlo: `python learn.py run 32`.

## In produzione

### Lo stesso percorso con Hugging Face

**Hugging Face** è un archivio pubblico di modelli già addestrati, con le librerie Python per usarli. Ogni pezzo che hai costruito ha il suo equivalente. Il codice si aspetta due file CSV con le colonne `text` e `label`, dove `label` è un numero da 0 a 4.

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

Il padding dinamico lo fa `Trainer` da solo, perché gli hai passato il tokenizer. `warmup_steps=0.1` vuol dire: warmup nel primo 10% dei passi. **F1 macro** è la media degli F1 delle categorie, così anche quella più rara conta quanto le altre.

Al primo avvio compare un avviso: alcuni pesi sono stati inizializzati a caso. È normale, è la testa nuova.

`load_best_model_at_end` sceglie l'epoca migliore guardando il file di test. Per un numero onesto tieni da parte un terzo file, che nessuna scelta ha mai visto.

Poi il modello si usa così:

```python
from transformers import pipeline

sort = pipeline("text-classification", model="tickets/final")
print(sort("Il pacco risulta consegnato ma non è mai arrivato"))   # [{'label': ..., 'score': ...}]
```

### Quale modello scegliere

| Situazione | Da dove partire |
|---|---|
| Messaggi in italiano e in altre lingue | Un modello multilingue, come XLM-RoBERTa |
| Solo italiano | Un BERT italiano, cercandolo su Hugging Face per lingua |
| Solo inglese | DistilBERT se conta la velocità, un encoder recente se conta la qualità |
| Meno di 100 esempi | Encoder fermo e testa addestrata, oppure SetFit |
| Etichette che cambiano spesso | Un LLM con un prompt, senza nessun training |

Prima di scaricare un modello leggi la sua **model card**, la scheda che dice su quali testi è stato addestrato, i limiti e la licenza. Alcune licenze vietano l'uso commerciale.

**SetFit** è fatto apposta per i casi con pochi esempi: li confronta a coppie, "stessa categoria o no?", e così da 40 messaggi ricava centinaia di esempi di training.

### Quanto costa farlo girare

Un BERT ha circa 110 milioni di numeri, più o meno 440 MB; XLM-RoBERTa, che deve conoscere cento lingue, supera il gigabyte. Su una CPU normale un messaggio breve richiede in genere qualche decina di millisecondi, e per smistare la posta basta. Se non basta ci sono modelli più piccoli come DistilBERT, la quantizzazione e l'elaborazione a gruppi.

Rispetto a chiedere a un LLM, un modello piccolo costa molto meno a messaggio, risponde sempre con una delle tue categorie e può restare sui tuoi server. Un LLM si usa subito, senza etichette. Una combinazione frequente è far etichettare un primo gruppo di messaggi all'LLM, controllarli a mano e poi addestrare il modello piccolo.

### Dagli encoder agli LLM

Un **LLM** (*large language model*), come quelli dietro gli assistenti che usi in chat, è fatto con gli stessi blocchi. Cambia il compito del pretraining: invece di indovinare parole coperte, indovina **la parola successiva**, con la maschera causale della lezione sull'attention che gli impedisce di guardare avanti. Un modello così si chiama **decoder**, e una parola dopo l'altra può scrivere testi interi.

Il testo che gli mandi si chiama **prompt**. Per molti compiti basta scriverlo bene e non serve nessun training. Quando non basta si può fare fine-tuning anche di un LLM, ma con miliardi di parametri aggiornare tutto è troppo costoso: nella lezione su LoRA vedrai come cavarsela con lo 0,4%.

### Testi lunghi

La maggior parte di questi modelli legge al massimo 512 token, circa una pagina. Il resto viene tagliato in silenzio. Per un contratto puoi dividere il testo in parti, classificarle una per una e unire i risultati, oppure scegliere un encoder recente che accetta testi più lunghi.

## Errori tipici

**Saltare la baseline.** TF-IDF con una regressione logistica richiede dieci minuti. Se arriva a due punti dal transformer, forse hai già finito.

**Usare il tokenizer di un altro modello.** Non dà errori: i numeri sono validi, ma indicano altre parole. Il risultato è un modello che sembra stupido. Carica sempre tokenizer e modello con lo stesso nome.

**Un learning rate da training da zero.** Con 0,001 un BERT vero dimentica tutto nei primi passi, e la loss resta piatta. Parti da 2e-5.

**Pulire troppo il testo.** Togliere maiuscole, punteggiatura e articoli aiutava i metodi vecchi. Un transformer ha imparato da testi normali e quelle cose gli servono.

**Fidarsi di un solo training.** Con pochi esempi il risultato dipende dal seed: da zero, i tre tentativi vanno dal 33% al 43%. Ripeti e riporta la media.

**Messaggi doppi tra training e test.** Le risposte automatiche e i messaggi inoltrati si ripetono. Se la stessa frase sta da tutte e due le parti, il test è falsato: togli i doppioni prima di dividere.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| Token | Un pezzo di testo con il suo numero: una parola o una parte |
| Tokenizer | Il programma che divide il testo in token |
| Padding | Riempire i testi corti per dare a tutti la stessa lunghezza |
| Encoder | Un transformer che legge tutto il testo e dà un vettore per token |
| Connessione residua | Sommare l'ingresso di un blocco alla sua uscita |
| Layer norm | Riportare i numeri di un vettore su una scala comune |
| Pretraining | Il primo training, su moltissimi testi senza etichette |
| Masked language modeling | Imparare indovinando le parole coperte |
| Fine-tuning | Adattare un modello già addestrato al tuo compito |
| Testa | L'ultimo strato, quello che dà la risposta |
| Catastrophic forgetting | Perdere ciò che si sapeva imparando altro |
| TF-IDF | Un numero per parola: alto se è frequente qui e rara altrove |

## Esercizio: Preparare i testi per un transformer

Quattro funzioni che di solito restano nascoste dentro Hugging Face. Bastano Python e NumPy.

- **`tokenize`** divide il testo in pezzi, con `[CLS]` all'inizio e `[SEP]` alla fine. *Suggerimento: se una parola si blocca a metà, butta via anche i pezzi già trovati e metti un solo `[UNK]`. Quando tagli un testo lungo, lascia il posto per i due token speciali.*
- **`pad`** porta tutti i testi alla stessa lunghezza e crea la maschera. *Suggerimento: la lunghezza giusta è quella del testo più lungo del gruppo.*
- **`hide`** copre le parole con la regola usata per BERT: 80% `[MASK]`, 10% una parola a caso, 10% nessun cambiamento. *Suggerimento: estrai un secondo numero casuale per decidere tra i tre casi. Il bersaglio c'è anche per le parole lasciate com'erano.*
- **`mean_vector`** riassume ogni testo con la media dei vettori dei suoi token. *Suggerimento: dividi per il numero di token veri, non per la lunghezza della riga.*

Perché quel 10% lasciato uguale? Così il modello non può dedurre che ogni parola visibile sia quella giusta.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 32
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Con i pezzi `gio`, `##ca`, `##re`, `##cato`, `##tto`, `##li` dividi "giocare", "giocato" e "giocattoli". Quale finisce in `[UNK]` se togli `##tto`? *Suggerimento: ogni volta prendi il pezzo più lungo che combacia.*
2. **Quanto pretraining.** Ripeti il passo 4 con 0, 200, 500 e 1.500 passi e misura ogni volta la sola testa su 40 esempi. *Suggerimento: metti il training in una funzione che restituisce un encoder nuovo.*
3. **Sbloccare a metà.** Tieni fermi gli embedding e il primo blocco, addestra il secondo e la testa. Sta tra i due risultati del passo 5? *Suggerimento: `requires_grad_(False)` funziona anche su un singolo blocco.*
4. **Dati veri.** Cerca su Hugging Face un dataset di recensioni in italiano, prendine 200 e confronta TF-IDF con un modello pre-addestrato, con tre seed ciascuno. *Suggerimento: senza GPU usa un modello piccolo, testi brevi e una sola epoca.*

**Hai finito quando** hai una tabella con la baseline, il transformer e la variazione tra i seed, e da quella tabella sai dire se il modello grande si ripaga.

## Mettiti alla prova

**1. A che cosa serve il pretraining?**

- **A.** A imparare le categorie del tuo problema
- **B.** A imparare come si usano le parole, da testi senza etichette
- **C.** A comprimere il modello

<details>
<summary>Risposta</summary>

**B.** Indovinando le parole coperte il modello impara quali parole stanno insieme. Le categorie arrivano dopo, con pochi esempi.

</details>

**2. Che cosa fa la maschera di attention con i [PAD]?**

- **A.** Fa sì che le parole vere non li guardino
- **B.** Li cancella dalla tabella
- **C.** Li sostituisce con parole a caso

<details>
<summary>Risposta</summary>

**A.** I [PAD] servono solo a dare a tutti i testi la stessa lunghezza. Senza maschera entrerebbero nelle medie e sporcherebbero i vettori.

</details>

**3. Hai 40 esempi e un modello pre-addestrato. Che cosa provi per primo?**

- **A.** Ricominciare da zero con un modello più grande
- **B.** Addestrare solo la testa e tenere fermo il resto
- **C.** Un learning rate altissimo per fare prima

<details>
<summary>Risposta</summary>

**B.** Con così pochi esempi aggiornare tutto rischia di rovinare ciò che il modello sa già. Nella lezione: 96% contro 88%.

</details>

**4. Perché nel fine-tuning il learning rate parte piccolo e cresce per i primi passi?**

- **A.** Per risparmiare memoria
- **B.** Perché le GPU devono scaldarsi
- **C.** Perché all'inizio la testa è casuale e manderebbe al modello correzioni sbagliate e forti

<details>
<summary>Risposta</summary>

**C.** Il warmup lascia alla testa il tempo di diventare sensata prima di toccare davvero il resto del modello.

</details>

**5. Hai 4.000 messaggi etichettati e parole chiave molto chiare. Che cosa ti aspetti?**

- **A.** Che contare le parole vada bene quasi quanto un transformer
- **B.** Che il transformer sia sempre molto migliore
- **C.** Che nessuno dei due funzioni

<details>
<summary>Risposta</summary>

**A.** Nella lezione, con 4.000 esempi il metodo semplice arriva al 98,4% e il fine-tuning al 97,9%. Provalo sempre prima.

</details>

## Per approfondire

- [Hugging Face: Text classification](https://huggingface.co/docs/transformers/tasks/sequence_classification)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [SetFit: few-shot learning](https://huggingface.co/docs/setfit/index)

---

[← 31. Attention: come le parole si influenzano a vicenda](../../05-deep-learning-basics/31-attention/README.it.md) &nbsp;·&nbsp; [33. Imparare con pochi dati etichettati →](../33-few-labels/README.it.md)
