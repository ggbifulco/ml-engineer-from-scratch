[ML Engineer from scratch](../../../README.md) / [Classic machine learning](../README.md)

# Clustering and PCA: finding groups without labels

What kinds of customers do we have? Nobody wrote the answer in the data. You build k-means and PCA from scratch and learn to tell when the groups really exist and when you are imagining them.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 150 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/02-classic-machine-learning/15-clustering-pca/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/clustering-pca)

## Why you need it

The marketing manager of a gym asks you: "What kinds of members do we have?". You have a table with visits, spend and times. There is no "kind" column, because nobody knows what the kinds are. That is exactly what they want you to tell them.

So far every example had the right answer: the price of the flat, fraud or not. That was **supervised learning**. Now we move to the other area of the map, **unsupervised learning**: there are no answers, and the questions become two:

- are there **groups** of similar items? That is **clustering**;
- can I describe these data with **fewer numbers**, without losing much? That is **dimensionality reduction**, and the classic method is called **PCA**.

They are handy tools for exploring, but they have a dangerous flaw: **they always give an answer**. If there are no groups in the data, the algorithm hands you four anyway, complete with a colourful chart. On those four groups someone will build a campaign.

So in this lesson you will spend half the time building the methods and the other half doubting the results. You need the lesson on the distance between vectors and the one on SVD, in linear algebra.

## How it works

### K-means: two moves, repeated

Let us put each member on a chart: visits a month horizontally, spend vertically. We want two groups. **K-means** starts with any two points, the **centres**, and repeats two moves:

1. **assign** each person to the nearest centre;
2. **move** each centre to the mean of its people.

![Three turns of k-means](figures/turns.en.svg)

*The crosses are the centres. They start badly placed, both at the bottom, and find their place in two turns.*

When nobody changes group any more, you are done. That is where the name comes from: *k* is the number of groups, *means* are the averages.

What the algorithm tries to make small is called **inertia**: the sum of the squared distances between each point and its centre.

$$
\text{inertia} = \sum_{i=1}^{n} \lVert x_i - c_{g(i)} \rVert^2
$$

$x_i$ is a person, $g(i)$ is their group, $c_{g(i)}$ is the centre of that group. Both moves can only lower the inertia, so the algorithm always stops. But careful: it stops in *a* minimum, not necessarily the best one.

### Starting well

If two centres start inside the same group they can stay there forever, while two other groups share a single centre. There are two remedies, used together:

- **k-means++**: the first centre is random, the next ones are drawn with higher probability for points far from those already chosen;
- **more attempts**: you start again ten times and keep the result with the lowest inertia.

### How many groups?

You have to tell the algorithm, and inertia does not help: **it always drops** when you add groups. With one group per person it is zero.

A better measure is the **silhouette**. For each person you compute two average distances: $a$, from the people in their group, and $b$, from those in the nearest other group.

$$
s = \frac{b - a}{\max(a, b)}
$$

Close to 1: the person is fine where they are. Close to 0: they sit between two groups. Negative: they ended up in the wrong group. If on average your people are 2 apart from each other and 8 from the group next door, $s = 6/8 = 0.75$.

![Inertia and silhouette as the number of groups changes](figures/how-many.en.svg)

*Inertia always drops, though with an "elbow" at 4. Silhouette has a maximum right there.*

### Do the groups really exist?

Here is the point almost everyone skips.

![K-means on real groups and on pure noise](figures/noise.en.svg)

*On the left four real groups. On the right a single cloud, sliced like a cake.*

On the right there is nothing to find, yet the result is tidy, colourful and with groups of similar size. Three checks not to fall for it:

| Check | Question | How |
|---|---|---|
| **Separation** | Are the groups apart? | Silhouette, and a look at the chart |
| **Stability** | Do other data give the same groups? | Repeat on two halves and compare |
| **Usefulness** | Would anyone do different things with each group? | Ask those who will use them |

The third is the most important. Groups that are a little blurred but useful are worth more than perfect groups that change no decision.

### PCA: looking from the right direction

Now the other question. For each person you know running speed, pulse at rest, steps a day and height. The first three basically tell the same story: how fit they are. Could you sum them up in a single number?

**PCA** (*Principal Component Analysis*) looks for the direction along which the points spread the most. Think of the shadow of a bicycle: from the side you recognise it, from the front it is just a line. PCA finds the side from which the shadow says the most.

![The direction in which the points spread the most](figures/direction.en.svg)

*Projecting onto the orange arrow loses little. Projecting onto the green one would lose almost everything.*

The first **component** is the one with the largest variance. The second is the best among those perpendicular to the first, and so on. If $\tilde{X}$ are the data with the mean removed, the directions are found with SVD, which you know:

$$
\tilde{X} = U\,S\,V^\top
$$

The rows of $V^\top$ are the directions. The numbers in $S$ say how much the data spread along each, and the share of variance explained by direction $j$ is:

$$
\frac{s_j^2}{s_1^2 + s_2^2 + \dots}
$$

To compress you project the data onto the first directions: $\tilde{X} V_k$, where $V_k$ has the first $k$ directions as columns.

### First of all, the same scale

Steps a day go from 2,000 to 15,000, speed from 6 to 18. For PCA, which looks for variance, steps are a thousand times more important. Not because they are: because of the unit of measurement.

![The weight of each column in the first direction](figures/scale.en.svg)

*With the original units the first direction is "steps" and nothing else. On the same scale, the three measures of fitness count equally and height counts zero.*

The same goes for k-means, which uses distances. So **standardise**, unless the columns already have the same unit.

### When there are too many columns

With hundreds of columns something strange happens: all the points become almost equally far from each other.

![The distribution of distances with 2, 20 and 500 columns](figures/crowded.en.svg)

*With 2 columns there are near and far points. With 500 all distances are between 8.5 and 10.*

It is the **curse of dimensionality**. "The nearest" hardly means anything any more, and a method based on distances spins its wheels. That is why with text and images you first reduce the dimensions, then group.

## Build it

### Step 1: k-means by hand

Six members and two centres badly placed on purpose: the first two people, who belong to the same group. `A[:, None] - B[None]` is broadcasting: it computes all the differences between each person and each centre.

```python
import numpy as np

visits = np.array([1, 2, 2, 9, 10, 11])                    # visits a month
spend = np.array([12, 15, 10, 40, 45, 38])                 # euros per visit
people = np.c_[visits, spend].astype(float)

def distances(A, B):                                       # squared, every row from every centre
    return ((A[:, None] - B[None]) ** 2).sum(-1)

centres = people[[0, 1]]                                   # start from two people, badly chosen
for turn in range(4):
    group = distances(people, centres).argmin(1)           # 1. everyone to the nearest centre
    print(f"turn {turn}: groups {group}, centres {centres.round(1).tolist()}")
    centres = np.array([people[group == j].mean(0) for j in (0, 1)])   # 2. centres to the middle
```
```text
turn 0: groups [0 1 0 1 1 1], centres [[1.0, 12.0], [2.0, 15.0]]
turn 1: groups [0 0 0 1 1 1], centres [[1.5, 11.0], [8.0, 34.5]]
turn 2: groups [0 0 0 1 1 1], centres [[1.7, 12.3], [10.0, 41.0]]
turn 3: groups [0 0 0 1 1 1], centres [[1.7, 12.3], [10.0, 41.0]]
```

In the first turn the second person ended up with the regulars, because the centre was that very person. By the second it is already fixed. From the third on nothing changes.

### Step 2: how much the start matters

We create four real groups of 80 points and run the algorithm 50 times, with a single attempt each. `p=d / d.sum()` gives each point a probability proportional to its squared distance from the nearest centre.

```python
rng = np.random.default_rng(1)

def kmeans(X, k, restarts=10, turns=50, spread_out=True):
    best = (np.inf, None)
    for _ in range(restarts):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                                  # far points are more likely to be chosen
            d = distances(X, C).min(1) if spread_out else np.ones(len(X))
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(turns):
            g = distances(X, C).argmin(1)
            C = np.array([X[g == j].mean(0) if (g == j).any() else C[j] for j in range(k)])
        inertia = distances(X, C).min(1).sum()
        if inertia < best[0]:
            best = (inertia, C)
    return best

true_centres = np.array([[0, 0], [6, 0], [0, 6], [6, 6]])
blobs = np.concatenate([c + rng.normal(size=(80, 2)) for c in true_centres])
for name, spread_out in {"random start": False, "k-means++": True}.items():
    results = [kmeans(blobs, 4, restarts=1, spread_out=spread_out)[0] for _ in range(50)]
    print(f"{name:12s} best {min(results):.0f}, worst {max(results):.0f}, "
          f"good starts {np.mean(np.array(results) < 1.05 * min(results)):.0%}")
```
```text
random start best 580, worst 2004, good starts 88%
k-means++    best 580, worst 1905, good starts 98%
```

Starting at random, about one time in eight the result is terrible: inertia more than three times higher. With k-means++ it happens one time in fifty. With ten attempts, practically never.

### Step 3: choosing the number of groups

```python
def silhouette(X, group):
    D = np.sqrt(distances(X, X))
    scores = []
    for i in range(len(X)):
        same = group == group[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)      # average distance from its own group
        b = min(D[i, group == j].mean() for j in set(group) if j != group[i])   # nearest other
        scores.append((b - a) / max(a, b))
    return np.mean(scores)

for k in range(2, 8):
    inertia, C = kmeans(blobs, k)
    group = distances(blobs, C).argmin(1)
    print(f"{k} groups: inertia {inertia:5.0f}, silhouette {silhouette(blobs, group):.2f}")
```
```text
2 groups: inertia  3364, silhouette 0.47
3 groups: inertia  1951, silhouette 0.54
4 groups: inertia   580, silhouette 0.69
5 groups: inertia   498, silhouette 0.61
6 groups: inertia   455, silhouette 0.52
7 groups: inertia   406, silhouette 0.43
```

Inertia keeps dropping even after 4. Silhouette rises to 0.69 and then falls: cutting a real group in two puts next-door neighbours in different groups.

### Step 4: the stability test

We split the data into two random halves, find the centres on each, then assign **all** the points with both. We cannot compare group numbers, because "group 0" of one half may be "group 3" of the other. We compare pairs: are these two people together in both cases?

```python
def stability(X, k, rounds=10):
    scores = []
    for _ in range(rounds):
        order = rng.permutation(len(X))
        half = len(X) // 2
        a, b = (distances(X, kmeans(X[part], k)[1]).argmin(1)
                for part in (order[:half], order[half:]))
        A, B = a[:, None] == a, b[:, None] == b            # which pairs are together?
        scores.append((A & B).sum() / (A | B).sum())
    return np.mean(scores)

noise = rng.normal(size=(320, 2)) * 3                      # one cloud, no groups at all
for name, X in {"four groups": blobs, "pure noise": noise}.items():
    group = distances(X, kmeans(X, 4)[1]).argmin(1)
    print(f"{name:11s} silhouette {silhouette(X, group):.2f}, stability {stability(X, 4):.2f}, "
          f"sizes {np.bincount(group)}")
```
```text
four groups silhouette 0.69, stability 0.98, sizes [80 81 79 80]
pure noise  silhouette 0.34, stability 0.43, sizes [87 72 92 69]
```

On noise the groups have reasonable sizes, and at first sight look plausible. But stability collapses from 0.98 to 0.43: with other data the cuts land elsewhere. It is the sign that you were seeing shapes in the clouds.

### Step 5: PCA with and without the same scale

We create 500 people with a hidden level of fitness, which influences speed, pulse and steps. Height has nothing to do with it.

```python
n = 500
fitness = rng.normal(size=n)                               # hidden: nobody measured it
speed = 12 + 2.0 * fitness + rng.normal(0, 0.7, n)         # km/h
pulse = 62 - 7 * fitness + rng.normal(0, 3, n)             # beats per minute at rest
steps = 8000 + 2500 * fitness + rng.normal(0, 900, n)      # steps a day
height = rng.normal(170, 9, n)                             # cm, unrelated
data = np.c_[speed, pulse, steps, height]

def pca(X):
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return S ** 2 / (S ** 2).sum(), Vt                     # share of variance, directions

share, directions = pca(data)
print("raw data:    share", share.round(3), "first direction", np.abs(directions[0]).round(2))
Z = (data - data.mean(0)) / data.std(0)
share, directions = pca(Z)
print("same scale:  share", share.round(3), "first direction", np.abs(directions[0]).round(2))
```
```text
raw data:    share [1. 0. 0. 0.] first direction [0. 0. 1. 0.]
same scale:  share [0.675 0.25  0.045 0.03 ] first direction [0.58 0.57 0.58 0.03]
```

With the original units the first direction is made only of steps and "explains 100%": a beautiful number, and completely useless. On the same scale, speed, pulse and steps weigh 0.58, 0.57 and 0.58. The second direction, with 25%, is height.

### Step 6: compressing, and finding who does not fit

We use the first direction as a "fitness index" and compare it with the real one, which you would not normally know. Then we rebuild the data from 1, 2 or 3 numbers. `Z @ directions[:k].T` compresses, `codes @ directions[:k]` goes back.

```python
first = Z @ directions[0]                                  # four numbers become one
print("link with the hidden fitness:", abs(np.corrcoef(first, fitness)[0, 1]).round(2))
for k in (1, 2, 3):
    codes = Z @ directions[:k].T                           # compress
    back = codes @ directions[:k]                          # rebuild
    print(f"{k} numbers per person: lost {((Z - back) ** 2).sum() / (Z ** 2).sum():.1%}")

odd = np.array([[16.0, 78.0, 13000.0, 171.0]])             # very fast, but with a high pulse
z = (odd - data.mean(0)) / data.std(0)
gap = lambda A: ((A - A @ directions[:2].T @ directions[:2]) ** 2).sum(1)
print(f"rebuilding error: usually below {np.quantile(gap(Z), 0.99):.2f}, here {gap(z)[0]:.2f}")
```
```text
link with the hidden fitness: 0.97
1 numbers per person: lost 32.5%
2 numbers per person: lost 7.5%
3 numbers per person: lost 3.0%
rebuilding error: usually below 1.45, here 12.34
```

The correlation with the real fitness is 0.97: PCA found again a quantity that **nobody had measured**. With two numbers instead of four you lose only 7.5%.

The last line shows a very practical use. A person runs at 16 km/h and has 78 beats per minute at rest. Neither value is absurd on its own, but together they make no sense, and the reconstruction error reveals it: 12.34 against a limit of 1.45. This is how you find broken sensors and suspicious records.

### Step 7: too many columns

```python
for columns in (2, 20, 500):
    X = rng.uniform(size=(500, columns))
    d = np.sqrt(distances(X[:1], X[1:]))[0]
    print(f"{columns:3d} columns: nearest {d.min():.2f}, farthest {d.max():.2f}, "
          f"ratio {d.max() / d.min():.1f}")
```
```text
  2 columns: nearest 0.01, farthest 1.08, ratio 138.5
 20 columns: nearest 1.06, farthest 2.41, ratio 2.3
500 columns: nearest 8.46, farthest 9.63, ratio 1.1
```

With 2 columns the farthest point is 138 times as far as the nearest. With 500 only 1.1 times: everyone is "equally far".

Run it: `python learn.py run 15`.

## In production

### With scikit-learn

Standardisation, PCA and clustering fit in a single pipeline. `PCA(0.9)` keeps as many directions as needed to explain 90% of the variance.

```python
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), PCA(0.9), KMeans(n_clusters=4, n_init=10, random_state=0))
groups = model.fit_predict(X)

codes = model[:-1].transform(X)                            # everything except the last step
groups2 = HDBSCAN(min_cluster_size=30).fit_predict(codes)  # -1 means "in no group"
```

### Which clustering method?

| Method | Strength | Limit |
|---|---|---|
| **K-means** | Very fast, easy to explain | Wants round groups and you must say how many |
| **Gaussian mixture** | Oval groups, and a probability for each group | More delicate to train |
| **Hierarchical** | A tree of similarities, to cut wherever you like | Slow beyond a few thousand rows |
| **HDBSCAN** | Finds how many groups there are and leaves out isolated points | Needs tuning, and can discard many points |

### Text and images

The typical recipe has four steps: turn each text into an **embedding**, a vector that represents its meaning; reduce the dimensions; group; read about ten examples per group and give it a name. An LLM can suggest the name, but check it yourself.

### From groups to something people use

- Give each group a name people understand, such as "only comes in January", not "cluster 3".
- Describe it with two or three numbers: how many they are, how they differ from the average.
- If the groups feed a process, **freeze the centres**. If you recompute them every night, customers change group without having done anything and nobody trusts it any more.
- Decide in advance when to redo them: every six months, or when too many new customers end up far from all the centres.

### Seeing a lot of data in two dimensions

For charts people often use **t-SNE** and **UMAP**, which show groups more separated than PCA. They are useful for exploring, but they distort: the size of the blobs and the distance between them have no reliable meaning. Do not use them as input for clustering without checking the results on the original data.

## Where it breaks

**You tell a story about noise.** Four groups, four colours, four catchy names: it is convincing even when there is nothing there. Before naming the groups, run the stability test.

**You forget the scale.** With spend in euros and visits in units, the groups form only on spend. Standardise and check which columns really differ between groups.

**You look for groups with shapes k-means cannot see.** Two rings one inside the other, or long thin stripes: k-means cuts them in half. Look at the data in two dimensions and try HDBSCAN.

**You choose the number of groups "by eye" from the elbow.** Often you cannot see the elbow, and everyone puts it where it suits them. Use silhouette, stability and the opinion of those who will use the groups.

**You think the largest variance is the one that matters.** PCA does not know what you want to predict. A direction with 1% of the variance may be exactly the one that tells apart the customers who leave.

**You compute mean and directions on the test data too.** They are learned parameters, like the weights of a model. Compute them on the training set and apply them as they are to new data.

## Key terms

| Term | What it means |
|---|---|
| Unsupervised learning | Learning from data without the right answer |
| Clustering | Grouping similar items |
| Centre (or centroid) | The mean point of a group |
| K-means | The algorithm that alternates assigning and moving the centres |
| Inertia | The sum of the squared distances from the centres |
| k-means++ | A start that picks centres far from each other |
| Silhouette | How much better a point fits its group than the one next door |
| Stability | How much the groups repeat when the data change |
| PCA | The method that finds the directions in which data vary the most |
| Principal component | One of those directions |
| Explained variance | The share of variability kept by a component |
| Reconstruction error | How much is lost by compressing and going back |
| Curse of dimensionality | With many columns all distances become similar |

## Exercise: Starting well, and finding what does not fit

- **`kmeans_pp`** picks the starting centres. The first is a random row; each other one is drawn with probability proportional to the squared distance from the nearest centre already chosen. *Hint: `rng.choice(len(X), p=...)`, and watch out for the case where all the distances are zero.*
- **`PCA.fit`** learns the mean, the directions and the share of variance of each. The sign of a direction is arbitrary, so we fix it: the largest entry in absolute value must be positive. *Hint: use `np.linalg.svd` on the data with the mean removed.*
- **`PCA.transform`** compresses new data using the **learned** mean, not the mean of the new data.
- **`PCA.reconstruction_error`** compresses, goes back and measures how much was lost, row by row. High values point to unusual rows.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 15
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** Four points on a line: 1, 2, 8, 9. Start with the centres at 1 and 2 and do two turns of k-means with pen and paper. *Hint: after the first turn the centres are 1 and 6.33.*
2. **Change the scale.** In step 1 multiply the spend by 100 and then divide it by 100. Do the groups change? And after standardising? *Hint: to see it better, add a person who comes often but spends little.*
3. **The rings.** Create two rings of points, one of radius 1 and one of radius 5, and run k-means with 2 groups. Then try `HDBSCAN`. *Hint: a point on the ring is `(r·cos t, r·sin t)` with `t` random between 0 and 2π.*
4. **Noise or not?** Have someone prepare two files for you, one with real groups and one without, and find out which is which using only silhouette and stability. *Hint: compute the stability for several values of `k`.*

**Done when** you have grouped at least 500 real items, such as reviews, songs or expenses, and a person who does not know the project, reading five examples per group, gives names similar to yours in at least three groups out of four.

## Check your understanding

**1. You run k-means with 4 groups on completely random data. What do you get?**

- **A.** An error
- **B.** Four groups, as you asked
- **C.** A single group

<details>
<summary>Answer</summary>

**B.** The algorithm always splits. It is up to you to check that the groups are stable and useful.

</details>

**2. Adding groups lowers the inertia. Does it mean the result gets better?**

- **A.** Yes, the lower the better
- **B.** Only if there are many data
- **C.** No, it always drops: with one group per point it is zero

<details>
<summary>Answer</summary>

**C.** To choose how many groups you need other measures, such as silhouette and stability, plus common sense.

</details>

**3. Why should you standardise before PCA?**

- **A.** Because a column with large numbers, such as steps a day, would cover all the others
- **B.** Because PCA only accepts positive numbers
- **C.** To use less memory

<details>
<summary>Answer</summary>

**A.** PCA looks for where the data vary the most, and variance depends on the unit of measurement.

</details>

**4. A person runs at 16 km/h but has 78 beats per minute at rest. Taken alone, both measures are normal. How does PCA flag them?**

- **A.** It cannot
- **B.** By rebuilding them from a few numbers: whoever does not follow the others' pattern is rebuilt badly
- **C.** By looking only at the speed

<details>
<summary>Answer</summary>

**B.** PCA learned that high speed and low pulse go together. Whoever breaks this rule has a large reconstruction error.

</details>

**5. With 500 random columns, the nearest and the farthest points are almost at the same distance. What do you take from it?**

- **A.** That the data are wrong
- **B.** That k-means works better
- **C.** That it is better to reduce the dimensions before grouping

<details>
<summary>Answer</summary>

**C.** With many columns distance loses its meaning. Reducing to a few useful dimensions gives it back.

</details>

## Go deeper

- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)
- [Visualizing K-Means Clustering, Naftali Harris](https://www.naftaliharris.com/blog/visualizing-k-means-clustering/)

---

[← 14. Decision trees, random forests and gradient boosting](../14-gradient-boosting/README.md) &nbsp;·&nbsp; [16. Splitting data and avoiding leakage →](../../03-evaluating-a-model-properly/16-data-splits-leakage/README.md)
