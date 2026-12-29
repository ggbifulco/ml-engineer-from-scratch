[ML Engineer from scratch](../../../README.md) / [Language models and recommendations](../README.md)

# Fine-tuning with LoRA

Teaching a new behaviour to an already trained model, changing less than 1% of its numbers. You build LoRA from scratch, compare it with full fine-tuning and understand when you do not need it.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 105 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/32-lora-finetuning/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/lora-finetuning)

## Why you need it

A company sorts customer requests into 40 categories, with internal rules nobody outside knows. The prompt has grown to six pages. It works fairly well, but every request pays for six pages of instructions, and on certain categories the model keeps getting it wrong.

They do have, though, 5,000 requests already sorted by people. Instead of **explaining** the rules in words, you can show them to the model and let it learn them from the examples. This is **fine-tuning**: you take an already trained model and continue the training for a short while, with your own data.

The problem is size. A model with 8 billion weights, for full training, asks for almost 100 GB of memory. **LoRA** is the idea that made fine-tuning accessible: the original weights stay still, and you learn only a small **correction**. The result is a file of a few tens of megabytes, which can be switched on and off.

In this lesson you will see:

- when fine-tuning is really needed, and when it is the wrong answer;
- why a correction can be described with very few numbers;
- how to build LoRA in fifteen lines;
- how well it does with few examples, and what it makes the model forget;
- how the data is prepared, which is the part that matters most.

You need the lessons on matrices and on the neural network, and to know how a transformer is made.

## How it works

### Do you really need it?

Fine-tuning is often the first idea that comes to mind. It should be the third.

| The problem | What to try |
|---|---|
| it does not follow the instructions well | a clearer prompt, a few examples |
| it does not know your documents or today's data | RAG (finding the right documents and giving them to the model with the question), or a tool, that is a function the model can call |
| it must always use a certain format | structured outputs |
| you need a behaviour that is hard to explain in words, and have hundreds of examples | **fine-tuning** |
| a large model does it well, but costs too much | **fine-tuning** a small one, on the large one's answers (if the licence allows it) |

The rule to remember: fine-tuning teaches **how to behave**, not **what is true**. If you teach it the prices in the catalogue, next month they will be wrong and you will have to redo everything.

### The idea: learning the difference

In a layer there is a large matrix of weights $W$. Full fine-tuning modifies all of it. LoRA leaves it as it is and adds a correction:

$$
W' = W + \frac{\alpha}{r} \, B A
$$

- $W$ is the original matrix, **frozen**: it never changes;
- $A$ has $r$ rows and as many columns as there are input values;
- $B$ has as many rows as there are output values, and $r$ columns;
- $r$ is the **rank**, a small number you choose, for example 8;
- $\alpha$ sets how much the correction weighs.

Multiplying a tall narrow matrix by a short wide one gives a large one:

![Two thin matrices instead of a large one](figures/lowrank.en.svg)

*The drawing is not to scale: with rank 8 and side 4,096 the strips would be invisible.*

How many numbers are learned? With input and output of side $d$:

$$
\text{full: } d^2 \qquad \text{LoRA: } 2\,d\,r
$$

With $d = 4096$ and $r = 8$: 16,777,216 against 65,536. **0.4%.**

### Why are so few numbers enough?

A matrix produced this way cannot be just anything: it is forced to be "simple". The rank measures in how many **independent directions** a matrix can act. An example: "make everything more formal" is a single direction, even if it touches millions of weights. LoRA's bet is that adapting a model to a task requires few directions of this kind, because the model already knows almost everything it needs. In practice it works surprisingly well, as long as the new task is not too far from what it knows.

### Starting from zero, literally

![The original stays, the correction is added](figures/paths.en.svg)

*The input takes two roads, and the results are added.*

At the start $A$ contains random numbers and $B$ all zeros. The product is zero, so at the first step the model answers **exactly** like the original. From there training moves away as much as needed.

Why not set both to zero? Because the gradient of $B$ depends on $A$ and that of $A$ depends on $B$: with two zeros, neither would ever learn.

### What it has to learn

In training an LLM the model predicts every token from the previous ones. But we do not want it to learn to write the customers' questions. So the loss is computed only on the **answer**:

![The loss looks only at the answer](figures/mask.en.svg)

*The end signal must be learned too, otherwise the model never stops writing.*

### Frozen and compressed: QLoRA

If the original weights do not change, you only need to read them. So they can be kept in a compressed 4-bit form, which you will see in the lesson on quantisation, while the correction is trained in normal precision. It is called **QLoRA**, and it lets you adapt a model with 8 billion weights on a home graphics card.

## Build it

### Step 1: counting the numbers

```python
def full(d_in, d_out): return d_in * d_out
def low_rank(d_in, d_out, r): return r * (d_in + d_out)

d = 4096
print(f"the whole matrix: {full(d, d):>11,} numbers")
for r in (4, 8, 16, 64):
    print(f"rank {r:2d}: {low_rank(d, d, r):>11,} numbers, {low_rank(d, d, r) / full(d, d):6.2%}")
```
```text
the whole matrix:  16,777,216 numbers
rank  4:      32,768 numbers,  0.20%
rank  8:      65,536 numbers,  0.39%
rank 16:     131,072 numbers,  0.78%
rank 64:     524,288 numbers,  3.12%
```

Even with rank 64, which is already high, you stay at 3%.

### Step 2: seeing what rank is

First, a small product: 4 numbers times 4 numbers give 16. Look at the rows: they are all **multiples** of the first. It is the proof that there is a single direction.

Then a measurement. The function `svd` breaks a matrix down into its directions, from the most important to the least. We keep only `r` of them and look at how much is lost.

```python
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
```
```text
8 numbers become 16:
 tensor([[ 3.,  0.,  1.,  2.],
        [ 6.,  0.,  2.,  4.],
        [ 0.,  0.,  0.,  0.],
        [-3., -0., -1., -2.]])
random matrix: lost with rank 1, 3, 8:  97%  92%  79%
simple change: lost with rank 1, 3, 8:  78%   3%   2%
```

The random matrix cannot be summarised: with 8 directions 79% is still lost. The other came from 3 directions plus some noise, and with 3 almost everything is kept. LoRA works if the correction you need looks like the second one.

### Step 3: the LoRA layer

`LoRALinear` wraps an existing layer. `requires_grad = False` tells PyTorch not to compute gradients for those weights: that is the freezing.

```python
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
```
```text
same answers before training: True
numbers to train: 18,817 -> 2,116
```

The answers are identical, as expected, and the numbers to train fall from 18,817 to 2,116. In such a small network that is still 11%: the saving grows with the size of the matrices.

### Step 4: the test, with few examples

The network first learns a task with 4,000 examples. Then a new task arrives, similar but shifted, with only **150** examples. We compare four choices, on 2,000 cases never seen.

```python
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
```
```text
error on 2,000 unseen examples        new task   old task   trained numbers
base, untouched                         0.282      0.001          0
new network, 150 examples               0.378      0.373     18,817
full fine-tuning, 150 examples          0.039      0.217     18,817
LoRA, 150 examples                      0.023      0.230      2,116
```

![With few examples it is worth starting from what is already known](figures/results.en.svg)

*With 150 examples, learning from scratch does worse than doing nothing.*

Three things to notice:

- The **new network** fails: 150 examples are not enough to learn everything. The others start from what the base already knew.
- **LoRA does better than full fine-tuning**, with nine times fewer numbers. With little data, having less freedom helps: it is harder to learn by heart. With a lot of data the advantage usually disappears or reverses.
- Look at the **old task** column: the error goes from 0.001 to over 0.2, in both cases. The network has **forgotten**. LoRA does not protect from this.

### Step 5: merging, or switching off

The correction can be added to the weights once and for all: same answers, no extra computation. Or you keep it separate, and then setting the scale to zero is enough to go back to the original.

```python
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
```
```text
largest difference after merging: 0.000001
adapter off = original model:    True
```

Here is LoRA's real advantage with regard to forgetting: the starting model is still there, intact. With a single model in memory you can keep ten different corrections, one per customer or per task, and choose which to apply to each request.

### Step 6: masking the question

For each token there is a label, that is what the model should write. On the question's tokens we put `-100`, the value PyTorch's loss skips.

```python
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
```
```text
token                 ? <assistant>     Shipped          on           3         May       <end>
to predict            -           -     Shipped          on           3         May       <end>
loss on everything: 1.18
loss on the answer: 2.30
```

In the example with numbers, the model is excellent on the first two tokens, which are the question, and guesses the other two at random. Counting everything the loss looks decent (1.18). Looking only at the answer shows the problem: 2.30, which is exactly the value of someone choosing at random among 10 possibilities ($\ln 10$, as in the lesson on entropy).

### Step 7: how much memory is needed

During training there are not only the weights. For every number **being learned** you also need the gradient and the two values Adam keeps in memory.

```python
def gigabytes(numbers, bits): return numbers * bits / 8 / 1e9

model, rank, layers, wide = 8e9, 16, 32, 4096    # an 8-billion model, LoRA on 4 matrices per layer
adapter = layers * 4 * low_rank(wide, wide, rank)
print(f"adapter: {adapter / 1e6:.1f} million numbers, {adapter / model:.2%} of the model, "
      f"{gigabytes(adapter, 16) * 1000:.0f} MB")
rows = {"full fine-tuning": gigabytes(model, 16) + gigabytes(model, 16) + gigabytes(2 * model, 32),
        "LoRA":             gigabytes(model, 16) + gigabytes(adapter, 32) * 4,
        "QLoRA (4 bit)":    gigabytes(model, 4) + gigabytes(adapter, 32) * 4}
for name, gb in rows.items(): print(f"{name:17s} about {gb:5.1f} GB, plus the activations")
```
```text
adapter: 16.8 million numbers, 0.21% of the model, 34 MB
full fine-tuning  about  96.0 GB, plus the activations
LoRA              about  16.3 GB, plus the activations
QLoRA (4 bit)     about   4.3 GB, plus the activations
```

From 96 to 16 GB, and to little more than 4 with compressed weights. That is not everything: you must add the intermediate values, which grow with the length of the texts and the number of examples at a time. With QLoRA on an 8-billion model, as an order of magnitude reckon on 10 to 16 GB.

Run it: `python learn.py run 32`.

## In production

### With the libraries

Hugging Face's TRL and PEFT libraries do everything you have built, mask included:

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

data = load_dataset("json", data_files="examples.jsonl", split="train")   # prompt + completion
trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=data,
    args=SFTConfig(output_dir="my-adapter", num_train_epochs=3, learning_rate=2e-4),
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM"),
)
trainer.train()
trainer.save_model()                     # only the adapter: a few tens of MB
```

Each line of the file contains a `prompt` and `completion` pair. With this format, the loss is computed only on the second.

### Values to start from

| Value | Start | If it does not work |
|---|---|---|
| rank `r` | 8 or 16 | raise it if the training loss stays high |
| `lora_alpha` | twice `r` | usually no need to touch it |
| learning rate | from 0.0001 to 0.0002 | lower it if the loss jumps |
| passes over the data | from 1 to 3 | stop when the **validation** loss rises again |

### Data matters more than anything

500 examples read and corrected by a person are worth more than 20,000 generated and never looked at. The model imitates what it sees, mistakes included. Before training:

- read at least 100 examples chosen at random;
- remove duplicates and contradictions: two equal requests with different categories teach guessing;
- include the cases where the right answer is "I don't know" or "ask a person";
- remove personal data: a model can repeat it word for word;
- set aside 10-20% of the examples for the final test, and never touch them.

### One good example and three to throw away

Task: sorting requests into categories, with one line of explanation. A good example:

> **Request:** I received the lamp but the glass is broken, what do I do?
> **Answer:** transport_damage. The product arrived broken.

It is short, uses the exact name of the category and explains with words taken from the request. Now three examples that would do damage:

| Example | What it teaches |
|---|---|
| "Broken glass" → `return`, while elsewhere identical cases are `transport_damage` | to choose at random between the two |
| "Broken glass" → `transport_damage. I am so very sorry about this! We will try to…` | to write apologies nobody asked for |
| "Hello" → `transport_damage` | that this category is fine when you do not know |

The second case is instructive: the model does not tell the parts you care about from the others. It imitates **everything**: length, tone, punctuation, typing errors. Before training ask yourself, for each example: "Would I like a thousand answers exactly like this?".

Check the balance too. If 70% of the examples are `shipping`, the model will learn that when in doubt it is best to say `shipping`. Reduce the categories that are too frequent, or collect more cases of the rare ones.

### The comparison you must always make

Three columns, on the same test cases: the base model with a good prompt, the adapted model, a larger model with a good prompt. For each: quality, cost per request, time. Add a fourth test on **generic** tasks, to measure how much it has forgotten. The first column often turns out to be enough.

### And then?

With fine-tuning you show the right answer. Sometimes it is easier to say "of these two I prefer the first". To learn from **preferences** there are other methods, such as **DPO**, usually applied after this step and with the same libraries. In the AI Engineer path there is a lesson in which you build it from scratch.

## Where it breaks

**Learning the questions too.** Without the mask the model becomes good at writing messages from angry customers. Check the labels of one example, by printing them.

**The forgotten end signal.** If it is missing from the examples, the model does not know when to stop and goes on to the limit.

**A different format in production.** Trained with one conversation template and used with another, the model loses most of what it learned. Use the same *chat template* at both moments.

**Teaching facts.** Fine-tuned on company documents, the model learns the **tone** of the documents, and confidently makes up the contents. For contents there is RAG.

**A final test on data already seen.** If the same requests, perhaps reworded, are in both training and test, the result is inflated.

**Looking only at the training loss.** It always goes down. It is the validation loss that tells you when to stop.

**No comparison with the prompt.** After two weeks of work you find out that five examples in the prompt were enough.

## Key terms

| Term | What it means |
|---|---|
| **Fine-tuning** | Continuing the training of an already trained model, with your own data. |
| **LoRA** | Leaving the weights still and learning a small correction. |
| **Rank** | In how many independent directions a matrix can act. |
| **Adapter** | The file with the correction only. |
| **Freezing** | Excluding some weights from training. |
| **Merging** | Adding the correction to the original weights. |
| **QLoRA** | LoRA with the original weights compressed to 4 bits. |
| **Mask** | Marking which tokens the loss must ignore. |
| **Catastrophic forgetting** | Losing earlier skills while learning a new one. |
| **DPO** | A method for learning from pairs of answers, one preferred to the other. |

## Exercise: Inject LoRA into any model

In the lesson the network was a simple list of layers. Real models are nested: blocks inside blocks. Here you write the heart of a library like PEFT.

- **`LoRA.forward`**: the original layer's result plus the correction, multiplied by the scale.
- **`inject`**: freezes the whole model, then replaces every linear layer whose name is in the list. *Hint: first collect the list of layers to change, then change them. If you modify the model while walking through it, you end up wrapping the layers you have just created too.*
- **`adapter_state`**: only the numbers being learned. It is the small file you would save.
- **`labels_for`**: joins question and answer, and puts `-100` on everything the loss must ignore: the question and the final padding.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 32
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **Easy.** Compute how many numbers rank 16 LoRA trains on a matrix with 4,096 inputs and 1,024 outputs, and what percentage that is. *Hint: `low_rank` already accepts two different sides.*
2. **Easy.** In step 4 try rank 1, 2, 4 and 16. From which rank on does the error stop improving? *Hint: `add_lora(base, r=…)`. Repeat with two different seeds before drawing conclusions.*
3. **Medium.** Reduce forgetting: add to the 150 new examples 150 examples of the old task. How do the two columns change? *Hint: here the two tasks contradict each other on the same inputs, so expect a compromise. What would the model need to tell them apart?*
4. **Hard.** Fine-tune a small open model on a classification task, with at least 300 examples checked by you. *Hint: the free GPU of an online notebook is enough, with a model of less than a billion weights.*

**Done when** you have the three-column table (base with prompt, adapted model, large model) and can say which one you would use and why.

## Check your understanding

**1. The assistant does not know the products' up-to-date prices. What do you do?**

- **A.** Fine-tuning every time a price changes
- **B.** You provide the prices in the context, with a search or a tool
- **C.** You use a higher rank

<details>
<summary>Answer</summary>

**B.** Fine-tuning teaches behaviours. Facts that change belong in the context.

</details>

**2. A 4096 × 4096 matrix has about 16.8 million numbers. With rank 8 LoRA, how many do you train?**

- **A.** About 65 thousand
- **B.** 8
- **C.** About 2 million

<details>
<summary>Answer</summary>

**A.** 8 × (4096 + 4096) = 65,536, that is 0.4%.

</details>

**3. Why does matrix B start at zero?**

- **A.** To save memory
- **B.** To avoid overfitting
- **C.** So at the start the correction is nil and the model behaves like the original

<details>
<summary>Answer</summary>

**C.** You start from a model that works, and move away only as much as needed.

</details>

**4. Why is the user's question masked during training?**

- **A.** For privacy
- **B.** Because we want the model to learn to write the answers, not the questions
- **C.** Because it is too long

<details>
<summary>Answer</summary>

**B.** The model reads it, but the loss does not count it.

</details>

**5. Fine-tuning improved the new task. What else must you measure?**

- **A.** The number of parameters
- **B.** The training loss
- **C.** Whether the model got worse at what it could do before

<details>
<summary>Answer</summary>

**C.** It is called catastrophic forgetting. It happens with LoRA too.

</details>

## Go deeper

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [Hugging Face TRL: SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)

---

[← 31. Learning with few labelled data](../31-few-labels/README.md) &nbsp;·&nbsp; [33. Evals: testing an LLM application →](../33-llm-evals/README.md)
