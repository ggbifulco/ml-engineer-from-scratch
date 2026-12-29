[ML Engineer from scratch](../../../README.md) / [Classic machine learning](../README.md)

# The ways of learning: a map of machine learning

Supervised, unsupervised, semi-supervised, self-supervised, reinforcement: five words for a single question, where does the right answer come from. You try them on a belt of peaches, and meanwhile build your first two models: k-NN and SVM.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/11-learning-types/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/learning-types)

## Why you need it

A cooperative harvests peaches. They arrive on a belt, and a machine measures the colour and firmness of each one. Now somebody asks you to "add machine learning". It sounds like one request, but look at how many things it can mean:

1. an expert has tasted 200 peaches and written "ripe" or "unripe". You want the machine to **learn to do as she does**;
2. nobody has tasted anything. You want to know **whether there are different kinds** of peaches;
3. the expert only had time for 6 peaches, but 10,000 have gone by on the belt;
4. you have thousands of photos with nothing written on them, and you want a model to **learn what a peach looks like**;
5. a robotic arm has to pick up the peaches without bruising them. Nobody knows how hard it should squeeze: **it can only try**.

The data are always peaches. What changes is **where the right answer comes from**, and everything depends on that: what you can ask, which method to use, how to tell whether it works. These five cases are the five ways of learning you will hear about all the time.

In this lesson you do two things. You draw the map, so that every lesson that follows has its place. And you build your first two models, **k-NN** and **SVM**: two very different ideas of what it means to learn from an example.

You need the distance between vectors, the dot product, standardisation and gradient descent, all covered in the maths module.

## How it works

### Five ways, one question

The right answer that comes with an example is called a **label**. "Ripe" is a label, and so is "it costs 200,000 euros". Here is what each of the five ways receives:

![What each way of learning receives](figures/signals.en.svg)

*The coloured circles have the answer, the grey ones do not.*

**Supervised learning.** Every example has its label, like an exercise book with the solutions. It comes in two kinds: if the answer is a category it is called **classification** (ripe or unripe), if it is a number it is called **regression** (how many days it keeps). It is the most used in companies, and you will spend most of the path on it.

**Unsupervised learning.** No labels. You can look for groups, compress the data or flag the odd items. The flaw is that there is no right answer to compare yourself with, so it is easier to tell yourself a story.

**Semi-supervised learning.** Few labels and a great many examples without. It is the normal situation in the real world, because data pile up by themselves while labels have to be written by someone.

**Self-supervised learning.** Nobody writes labels: **they are taken from the data themselves**. You cover a piece of the photo and ask the model to rebuild it, or you cover a word and ask it to guess. Nobody cares about the task itself, but to manage it the model has to understand how a peach is made, or how a language works. This is how large language models are born.

**Reinforcement learning.** There is no list of examples: there is someone who **acts**, and after each action receives a reward or a penalty. They know how it went, but not which move would have been best. And there is another difference: the data they collect depend on what they decide to do.

| If you have… | …start here | In the path |
|---|---|---|
| Examples with the answer | Supervised | From the next lesson |
| Only examples, and you want to understand them | Unsupervised | Clustering and PCA |
| Only examples, and you look for the odd ones | Anomaly detection | Module on evaluation |
| Few answers and many examples | Semi-supervised, self-supervised | Learning with few labelled data |
| Something that acts and can try | Reinforcement learning | Its own module |

The borders are not rigid. An assistant like the ones you use in chat has gone through three of these ways: it read billions of texts guessing the next word (self-supervised), it studied conversations written by people (supervised), then it was rewarded for the better answers (reinforcement).

### First model: asking the neighbours

Let us start from case 1. A new peach arrives: colour 57, firmness 4.4. Is it ripe? The simplest idea there is: look among those already tasted for the **most similar** ones, and answer as they do.

![The new peach asks its five nearest neighbours](figures/neighbours.en.svg)

*Four neighbours out of five are unripe: the answer is "unripe".*

It is called **k-nearest neighbours**, **k-NN** for short. As a formula:

$$
\hat{y} = \text{the most frequent answer among the } k \text{ examples with the smallest } \lVert x - x_i \rVert
$$

- $x$ is the new peach, a vector with colour and firmness;
- $x_i$ is one of the peaches already tasted;
- $\lVert x - x_i \rVert$ is the distance between the two, the one from the first lesson;
- $\hat{y}$, read "y hat", is the prediction.

There is no training. The model **is** the archive of examples, and all the work happens when the question arrives.

### How many neighbours?

With $k = 1$ you trust a single peach. If that was an odd case, a very red unripe one, you go wrong too. With $k = 15$ the odd cases end up in a minority.

![One neighbour follows every accident, fifteen see the overall shape](figures/k-choice.en.svg)

*On the left the border is jagged, on the right it is almost a line.*

But if you overdo it and ask 151 peaches out of 200, you hear the opinion of peaches that look nothing like the new one. The two excesses have a name you will meet everywhere:

- **overfitting**: the model has also learned the odd cases by heart ($k$ too small);
- **underfitting**: the model is too coarse to see the real shape ($k$ too large).

To find out you need a simple trick you will never forget again: you set aside some examples the model has never seen. The ones used for learning are the **training set**, the ones set aside are the **test set**. Only the mark on the latter counts.

### The unit of measurement changes the neighbours

There is a trap. Take the peach $P$, with colour 60 and firmness 3, and two candidates for being its neighbour:

| | Colour | Firmness | Distance from $P$ |
|---|--:|--:|--:|
| $A$, hard as a stone | 61 | 7 | $\sqrt{1^2 + 4^2} = 4.1$ |
| $B$, almost identical to the touch | 66 | 3.2 | $\sqrt{6^2 + 0.2^2} = 6.0$ |

$A$ wins, and it is absurd: 6 points of colour out of 100 are nothing, 4 kg of firmness are the difference between a peach and a stone. The column with large numbers is always in charge. The cure is the **standardisation** from the statistics lesson: subtract the mean and divide by the standard deviation. If here the deviations are about 15 and 1.5, the distances become 2.7 for $A$ and 0.4 for $B$. Now the right one wins.

### Second model: the widest street

k-NN carries all the peaches along. The **SVM** (*support vector machine*) does the opposite: it looks for a line that separates the two groups, and then the examples can be thrown away.

Many lines separate them. Which one do you choose? The SVM answers: the one that leaves **the most room** on both sides. Imagine you want to build a street between the ripe and the unripe peaches, as wide as possible.

![The widest street between ripe and unripe peaches](figures/street.en.svg)

*The peaches with a white ring are on the kerb, in the street or on the wrong side.*

The reason is common sense: tomorrow slightly different peaches will arrive, and with a wide street there is more room before a mistake. The line is written with a dot product, like the neuron you already know:

$$
\text{score}(x) = w \cdot x + b
\qquad\qquad
\text{width of the street} = \frac{2}{\lVert w \rVert}
$$

- $w$ are the weights, one per column; $b$ is a shift;
- a positive score means "ripe", a negative one "unripe", zero is the middle of the street;
- the two kerbs are where the score is $+1$ and $-1$.

The second formula is a surprise: to widen the street you have to **shrink the weights**. It makes sense, because with small weights the score grows slowly, and you have to travel further to go from $-1$ to $+1$.

### Paying for being on the wrong side

Real peaches are mixed, and no street is completely empty. So some exceptions are accepted, at a price. Let us write the right answer as $s = +1$ for ripe and $s = -1$ for unripe. The fine for each peach is the **hinge loss**:

$$
\text{loss} = \max\big(0,\; 1 - s \cdot \text{score}(x)\big)
$$

![Hinge loss: whoever is far enough on the right side costs nothing](figures/hinge.en.svg)

*Along the bottom, the score multiplied by the right answer, which is +1 or −1.*

Three examples with a ripe peach, so $s = +1$:

- score 2.5: the fine is $\max(0, 1 - 2.5) = 0$. It is safe;
- score 0.4: the fine is $0.6$. The side is right, but it stands in the middle of the street;
- score $-1$: the fine is $2$. It is on the wrong side.

Putting the two things together, wide street and few fines, you get what the SVM tries to make as small as possible:

$$
\underbrace{\tfrac{1}{2}\lVert w \rVert^2}_{\text{wide street}} \;+\; C \sum_i \underbrace{\max\big(0,\, 1 - s_i\,(w \cdot x_i + b)\big)}_{\text{fine of peach } i}
$$

$C$ decides how expensive the fines are. With a large $C$ the SVM bends over backwards to leave nobody on the wrong side, and risks overfitting. With a small $C$ it prefers a wide street and forgives more.

There is a beautiful consequence. Whoever is safe has a zero fine, so **they do not count at all**: you can remove them and the line does not move. Only the examples close to the street matter, the **support vectors**, which give the method its name.

### When a line is not enough: the kernel

Let us change the question: which peaches can be **sold**? Not the hard ones, but not the ones that are already mushy either. The good ones are in the middle, and no straight line can isolate a band.

![Peaches to sell are in the middle: a straight line cannot isolate them](figures/kernel.en.svg)

*The peaches to sell are in green, those to discard in orange.*

The solution mixes the two ideas of the lesson. Instead of one weight per column, there is one weight per **example**, and the score depends on how much the new peach resembles it:

$$
\text{score}(x) = \sum_i a_i\, s_i\, K(x_i, x) + b
\qquad\qquad
K(x_i, x) = e^{-\gamma \lVert x_i - x \rVert^2}
$$

- $K$ is the **kernel**, a measure of similarity: it is 1 for two identical peaches and falls towards 0 as they move apart. With $\gamma = 1$, at distance 1 it is 0.37 and at distance 2 it is 0.02;
- $a_i$ is the weight of example $i$, and it is zero for all those that are not support vectors;
- $\gamma$ (gamma) says how far the influence of an example reaches.

It is like k-NN, with two improvements: neighbours count more when they are closer, and useless examples disappear.

## Build it

### Step 1: the peaches

`harvest` makes up the peaches. The ripe ones tend to be red and soft, the unripe ones green and hard, but the two groups overlap, as in reality. The first 200 are the tasted ones, the other 2,000 will arrive tomorrow and only serve to give the mark.

```python
import numpy as np
rng = np.random.default_rng(3)

def harvest(n):
    """Peaches: colour from 0 (green) to 100 (red), firmness in kg. Label: is it ripe?"""
    ripe = rng.random(n) < 0.5
    colour = np.where(ripe, rng.normal(66, 13, n), rng.normal(48, 13, n))
    firmness = np.where(ripe, rng.normal(3.0, 0.9, n), rng.normal(5.6, 0.9, n))
    return np.c_[np.clip(colour, 0, 100), firmness], ripe.astype(int)

X, y = harvest(200)                                        # the expert has tasted these
X_new, y_new = harvest(2000)                               # these arrive tomorrow
for (colour, firmness), label in zip(X[:4], y):
    print(f"colour {colour:3.0f}   firmness {firmness:.1f} kg   {'ripe' if label else 'unripe'}")
```
```text
colour  68   firmness 3.3 kg   ripe
colour  79   firmness 3.0 kg   ripe
colour  50   firmness 4.1 kg   unripe
colour  42   firmness 5.8 kg   unripe
```

### Step 2: k-NN in three lines

The first line computes the distance of every new peach from every tasted peach, with broadcasting. The second sorts and keeps the `k` nearest. The third holds the vote: if the mean of the answers is above 0.5, "ripe" has won.

```python
def knn(X, y, queries, k):
    """The most frequent answer among the k nearest examples"""
    d = ((queries[:, None] - X[None]) ** 2).sum(-1)        # every query from every example
    nearest = np.argsort(d, axis=1)[:, :k]
    return (y[nearest].mean(1) > 0.5).astype(int)

for k in (1, 5, 15, 51, 151):
    seen, new = (knn(X, y, A, k) == b for A, b in ((X, y), (X_new, y_new)))
    print(f"k = {k:3d}   on peaches already seen {seen.mean():6.1%}   on new ones {new.mean():.1%}")
```
```text
k =   1   on peaches already seen 100.0%   on new ones 90.5%
k =   5   on peaches already seen  92.5%   on new ones 90.3%
k =  15   on peaches already seen  87.5%   on new ones 86.4%
k =  51   on peaches already seen  78.0%   on new ones 76.5%
k = 151   on peaches already seen  75.0%   on new ones 74.8%
```

With `k = 1` the mark on the peaches already seen is 100%, and it means nothing: every peach finds itself.

But something is off. We expected 15 neighbours to beat one, and instead raising `k` makes things steadily **worse**. Before blaming the method, remember the trap.

### Step 3: the same scale

Mean and deviation are computed on the 200 tasted peaches and applied, unchanged, to the new ones.

```python
mean, std = X.mean(0), X.std(0)
Z, Z_new = (X - mean) / std, (X_new - mean) / std          # same scale for both columns
for k in (1, 15, 51):
    print(f"k = {k:2d}   raw columns {(knn(X, y, X_new, k) == y_new).mean():.1%}"
          f"   same scale {(knn(Z, y, Z_new, k) == y_new).mean():.1%}")
```
```text
k =  1   raw columns 90.5%   same scale 91.3%
k = 15   raw columns 86.4%   same scale 93.3%
k = 51   raw columns 76.5%   same scale 93.7%
```

Here is the culprit. With raw columns the "neighbours" were just peaches of the same colour, and the more you asked, the more random ones got in. On the same scale 15 neighbours beat the single one, 93.3% against 91.3%, and 51 do fine as well.

Keep this episode in mind: the code gave no error, and the wrong conclusion ("`k = 1` is best") looked reasonable.

### Step 4: the street

`linear_svm` is gradient descent on the formula of the street. `inside` finds the peaches that pay a fine: only they enter the update. The term `w` on its own is the push to shrink the weights, that is, to widen the street.

```python
def linear_svm(X, y, C=1.0, steps=4000, lr=0.01):
    """The line with the widest street: gradient descent on the hinge loss"""
    s, w, b = 2 * y - 1, np.zeros(X.shape[1]), 0.0         # answers as -1 and +1
    for t in range(steps):
        inside = s * (X @ w + b) < 1                       # in the street, or on the wrong side
        step = lr / (1 + t / 400)                          # shorter and shorter steps
        w -= step * (w - C * (s[inside] @ X[inside]))
        b += step * C * s[inside].sum()
    return w, b

w, b = linear_svm(Z, y)
right = lambda w, b: ((Z_new @ w + b > 0) == y_new).mean()
support = (2 * y - 1) * (Z @ w + b) < 1.02                 # the peaches touching the street
width = 2 / np.linalg.norm(w)
print(f"weights {w.round(2)}, street {width:.2f} wide, new peaches {right(w, b):.1%}")
w2, b2 = linear_svm(Z[support], y[support])
print(f"only the {support.sum()} support vectors:"
      f" weights {w2.round(2)}, new peaches {right(w2, b2):.1%}")
```
```text
weights [ 0.68 -2.22], street 0.86 wide, new peaches 94.0%
only the 32 support vectors: weights [ 0.68 -2.22], new peaches 94.0%
```

Read the weights: colour pushes towards "ripe" (0.68), firmness pushes much harder the other way (−2.22). It is an advantage k-NN does not have: the model can be **told as a story**.

The second line is the promised proof. We threw away 168 peaches out of 200, keeping only the 32 close to the street, and the result is **identical**.

### Step 5: the band in the middle

Now the question is which peaches can be sold: neither hard nor mushy. `rbf` is the kernel. `kernel_svm` adjusts the weight of one example at a time: if its score is far from what it should be, it corrects it, staying between 0 and `C`.

```python
def sellable(A): return ((A[:, 1] > 2.6) & (A[:, 1] < 5.2)).astype(int)    # neither hard nor mush

def rbf(A, B, gamma=1.0):                                  # 1 for twins, almost 0 for strangers
    return np.exp(-gamma * ((A[:, None] - B[None]) ** 2).sum(-1))

def kernel_svm(X, y, C=10, turns=60):
    """One weight for each example, instead of one for each column"""
    s, K, a = 2 * y - 1, rbf(X, X) + 1, np.zeros(len(X))
    for _ in range(turns):
        for i in range(len(X)):                            # adjust one example at a time
            gap = 1 - s[i] * (K[i] @ (a * s))
            a[i] = np.clip(a[i] + gap / K[i, i], 0, C)
    return lambda Q: ((rbf(Q, X) + 1) @ (a * s) > 0).astype(int), a

ok, ok_new = sellable(X), sellable(X_new)
w, b = linear_svm(Z, ok)
predict, a = kernel_svm(Z, ok)
print(f"always the most common answer {max(ok_new.mean(), 1 - ok_new.mean()):.1%}")
print(f"straight line                 {((Z_new @ w + b > 0) == ok_new).mean():.1%}")
print(f"SVM with kernel               {(predict(Z_new) == ok_new).mean():.1%}"
      f"   ({(a > 1e-6).sum()} support vectors out of {len(a)})")
print(f"15 nearest neighbours         {(knn(Z, ok, Z_new, 15) == ok_new).mean():.1%}")
```
```text
always the most common answer 50.5%
straight line                 71.3%
SVM with kernel               97.4%   (39 support vectors out of 200)
15 nearest neighbours         92.0%
```

The straight line gets to 71%, the kernel to 97%, and 39 examples out of 200 are enough. k-NN does well too, 92%, because it never needed lines.

### Step 6: a stone on the belt, without labels

So far you have used the expert's answers. Now throw them away: you want to stop the belt when **something odd** goes by. Nobody gave you examples of odd things. But you know what a peach is like, so you can measure how **lonely** each item is: the distance from its fifth neighbour.

```python
belt = np.array([[60, 3.2], [45, 5.9], [52, 14.0], [95, 7.4]])           # a stone is on the belt
def loneliness(A, k=5):                                    # distance from the k-th nearest peach
    d = np.sqrt(((((A - mean) / std)[:, None] - Z[None]) ** 2).sum(-1))
    return np.sort(d, axis=1)[:, k - 1]

limit = np.quantile(loneliness(X_new), 0.999)
for item, far in zip(belt, loneliness(belt)):
    print(f"colour {item[0]:3.0f}, firmness {item[1]:4.1f}: distance {far:.2f}"
          f"   {'STOP THE BELT' if far > limit else 'fine'}")
```
```text
colour  60, firmness  3.2: distance 0.22   fine
colour  45, firmness  5.9: distance 0.19   fine
colour  52, firmness 14.0: distance 4.17   STOP THE BELT
colour  95, firmness  7.4: distance 1.85   STOP THE BELT
```

The limit is chosen so that it goes off for one normal peach in a thousand. The stone (firmness 14) is very far from everything. The last item is more interesting: very red and very hard. Neither value is impossible, but **together** they are never seen. It could be a plastic peach, or a nectarine in the wrong crate.

The same distance that was used to classify now finds anomalies, without a single label. The method is the same, the question has changed.

### Step 7: the robot that learns by squeezing

Last case: the robotic arm. There are five levels of grip. `intact` holds the probability that the peach stays whole, but the robot does not know it. It tries 25 times at random, then almost always uses the grip that has done best so far. One time in ten, though, it tries another.

```python
grip = [1, 2, 3, 4, 5]                                     # how hard the robot squeezes
intact = [0.10, 0.55, 0.90, 0.60, 0.15]                    # the robot does NOT know these numbers
tries, good = np.zeros(5), np.zeros(5)
for peach in range(500):
    if peach < 25 or rng.random() < 0.1: a = rng.integers(5)             # sometimes try at random
    else: a = np.argmax(good / np.maximum(tries, 1))       # otherwise the best so far
    tries[a] += 1
    good[a] += rng.random() < intact[a]                    # the reward: 1 if the peach is intact
print("grip     ", *[f"{g:5d}" for g in grip])
print("tries    ", *[f"{int(t):5d}" for t in tries])
print("estimate ", *[f"{v:5.0%}" for v in good / tries])
```
```text
grip          1     2     3     4     5
tries        14    12   430    27    17
estimate     7%   50%   88%   63%   18%
```

![The robot finds the right grip by trying](figures/grips.en.svg)

*Above each pair of bars, how many times the robot used that grip.*

It found out by itself that the right grip is number 3, and used it 430 times out of 500. The estimates of the others are rough, but it does not matter: it does not need them.

Notice the difference from the rest of the lesson. Nobody gave it a list of right grips. To know anything it had to **ruin a few peaches**, and every try is a choice between learning and earning. It is the heart of reinforcement learning, which has a module of its own.

Run it: `python learn.py run 11`.

## In production

### With scikit-learn

The same two models, with standardisation built in. This way mean and deviation are always computed on the right data, and you cannot forget them.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

models = {
    "k-NN": KNeighborsClassifier(n_neighbors=15),
    "linear SVM": SVC(kernel="linear", C=1.0),
    "SVM with kernel": SVC(kernel="rbf", C=10.0, gamma=1.0),
}
for name, model in models.items():
    model = make_pipeline(StandardScaler(), model).fit(X, y)
    print(name, model.score(X_new, y_new))
```

### When to really use them

| | k-NN | SVM |
|---|---|---|
| **Training** | None: just store the data | Slow beyond a few tens of thousands of rows, if there is a kernel |
| **Answer** | Slow, compares with the whole archive | Fast, uses only the support vectors |
| **Adding an example** | Immediate | You have to retrain |
| **To be tuned** | $k$ and the distance | $C$, the kernel and $\gamma$ |
| **Where it shines** | Searching for similar items | Few examples and many columns |

On company tables today a third method almost always wins, gradient boosting, which you will meet in three lessons. But today's two ideas are very much alive:

- **k-NN is behind every search by similarity**: "similar products", duplicate photos, documents to hand to an assistant. Only the way of turning things into vectors changes;
- **the idea of the margin** comes back in models that learn to keep similar things close and different ones far apart.

### Choosing the right way

Before choosing an algorithm, put these questions to whoever is asking for the work:

1. **What decision will you take with the answer?** If they do not know, often you need an analysis, not a model.
2. **Is there already someone who knows the right answer?** If so, how much does it cost to ask them 500 times?
3. **Does the answer arrive by itself, after a while?** If a customer cancels, you find out in three months. Those are free labels, you only have to wait.
4. **Is trying allowed?** A robot may bruise 50 peaches. A bank cannot grant loans at random to see how it goes.

It almost always pays to bring the problem back to the supervised case, the easiest to evaluate. A week spent labelling often yields more than a month spent on a refined method.

## Where it breaks

**You forget the scale.** It is the mistake of step 2, and it gives no message. It applies to all methods based on distance: k-NN, SVM, clustering. Decision trees, instead, do not mind.

**You trust the mark on data already seen.** The 100% of `k = 1` means nothing. The first number to look at is always the one on examples never seen.

**You call "unsupervised" a problem for which labels exist.** Before giving up, ask: customer service, reversed invoices, returned goods. Often the answer is already written in another system.

**You use k-NN with hundreds of useless columns.** Every column adds distance. If most of them are noise, the neighbours become random. Remove columns, or reduce them as you will see in the PCA lesson.

**You choose `C` and `gamma` by eye.** With a huge `gamma` every example influences only itself, and the SVM becomes a k-NN with `k = 1`. Try a grid of values and choose by looking at data set aside.

**You want reinforcement learning because it is fascinating.** If someone can write the right answer, supervised learning gets there first, costs less and breaks nothing.

## Key terms

| Term | What it means |
|---|---|
| Label | The right answer that comes with an example |
| Supervised learning | Learning from examples with the answer |
| Classification | Predicting a category |
| Regression | Predicting a number |
| Unsupervised learning | Looking for structure in data without an answer |
| Semi-supervised | Few labels and many examples without |
| Self-supervised | Labels are taken from the data themselves |
| Reinforcement learning | Learning by acting and receiving rewards |
| Training set and test set | The examples to learn from and those to give the mark |
| k-NN | Answering as the `k` most similar examples do |
| Overfitting | Learning by heart even the odd cases |
| Underfitting | Being too coarse to see the real shape |
| SVM | The model that looks for the widest street between two groups |
| Hinge loss | The fine for being in the street or on the wrong side |
| Support vector | An example close to the street: only these count |
| Kernel | A measure of similarity between two examples |

## Exercise: Two models from scratch: neighbours and a wide street

Two opposite ways of learning from the same examples: remembering them all, or keeping only a line.

- **`same_scale`** brings the columns to the same scale. *Hint: mean and standard deviation are computed on `X` only, then used for the new data too. A column that never changes would have zero deviation: in that case divide by 1.*
- **`knn`** answers like the majority of the `k` neighbours. *Hint: if votes are tied, the answer that comes first among the neighbours wins, starting from the nearest.*
- **`hinge_loss`** measures how wrong a line is, also counting those inside the street. *Hint: `np.maximum(0, 1 - margin)`.*
- **`best_k`** chooses `k` on data set aside. *Hint: if two values do equally well, keep the larger one: it is the more cautious.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 11
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Three tasted peaches, already on the same scale: $(0, 0)$ ripe, $(1, 0)$ unripe, $(0, 2)$ unripe. What does k-NN answer for the peach $(0.4,\ 0)$ with $k = 1$? And with $k = 3$? *Hint: with $k = 3$ they all vote.*
2. **Weighted neighbours.** Change `knn` so that every neighbour votes with weight $1 / \text{distance}$. Does it improve with `k = 51`? *Hint: add a tiny number to the distance, so as not to divide by zero.*
3. **How expensive the fines are.** Train `linear_svm` with `C` equal to 0.01, 1 and 100. How do the width of the street and the number of support vectors change? *Hint: with `C = 100` lower the learning rate, or the descent jumps back and forth.*
4. **Which way is it?** For each of these cases write which of the five ways you would use and where you would get the answers: predicting how many customers will enter a shop tomorrow; finding unusual bank transfers; letting a thermostat decide when to switch on; recognising the language of a message. *Hint: for one of these cases, two different answers are both good.*

**Done when** you have taken a problem from your work or your life, written in half a page which way of learning suits it, where the labels would come from and how much they would cost, and someone else has raised at least one objection that you were able to answer.

## Check your understanding

**1. You have 50,000 X-ray images, but only 300 with a diagnosis written by a doctor. You want to use them all to recognise a disease. What is it?**

- **A.** Semi-supervised learning
- **B.** Unsupervised learning
- **C.** Reinforcement learning

<details>
<summary>Answer</summary>

**A.** Few answers and many examples without one: that is the definition of semi-supervised.

</details>

**2. A k-NN with k = 1 never makes a mistake on the data it has already seen. What do you conclude?**

- **A.** That it is the best model
- **B.** That the data are easy
- **C.** Nothing: the nearest neighbour of every example is itself

<details>
<summary>Answer</summary>

**C.** On data it has already seen it only copies the answer. What counts is the result on new data.

</details>

**3. Why should the two columns be brought to the same scale before using k-NN?**

- **A.** To make the calculation faster
- **B.** Because otherwise the distance depends almost only on the column with large numbers
- **C.** Because k-NN does not accept decimals

<details>
<summary>Answer</summary>

**B.** Colour goes from 0 to 100, firmness from 1 to 8: without standardising, firmness almost disappears.

</details>

**4. You remove from the training data all the peaches that are not support vectors and retrain the SVM. What changes?**

- **A.** The line moves towards the centre
- **B.** The model gets worse, because it has fewer data
- **C.** Nothing: the line stays the same

<details>
<summary>Answer</summary>

**C.** Whoever is far from the street, on the right side, has zero loss and does not push the line anywhere.

</details>

**5. What sets reinforcement learning apart from supervised learning?**

- **A.** It always uses a neural network
- **B.** You only learn how well your choice went, not which one was right
- **C.** It needs no data

<details>
<summary>Answer</summary>

**B.** The robot finds out that the peach is bruised, but nobody tells it which grip would have worked. It has to try.

</details>

## Go deeper

- [scikit-learn: Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
- [scikit-learn: Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [A Few Useful Things to Know About Machine Learning, Pedro Domingos](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf)

---

[← 10. Git, environments and tests: working without fear of breaking everything](../../01-the-maths-you-need/10-git-testing/README.md) &nbsp;·&nbsp; [12. Linear regression: predicting a number →](../12-linear-regression/README.md)
