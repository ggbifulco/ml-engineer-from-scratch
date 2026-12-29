[ML Engineer from scratch](../../../README.md) / [Language models and recommendations](../README.md)

# Recommender systems: choosing what to show

Six hundred films, ten places on the screen. You build a system that learns tastes from who watched what, works for films that have just come out and is not fooled by clicks.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 145 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/06-language-models-and-recommendations/34-recommenders-ranking/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/recommenders-ranking)

## Why you need it

It is evening, you open a film app and have six hundred titles in front of you. You scroll for twenty minutes, choose nothing and switch off. All the app had to do was put the right one among the first ten.

A **recommender system** does this: for each person it chooses a few things to show out of very many. Online shops, music services, social networks and job sites use it. It is one of the uses of machine learning you find most often in companies, because the effect on revenue is measured straight away.

It looks like classification, "will they like it, yes or no?", but there are three complications you have not met so far:

- **almost all the data are missing**: each person has watched about twenty films out of six hundred;
- **the order matters**: good advice in tenth place is worth little, because few people get that far;
- **the model creates its own data**: tomorrow people will click on what the model shows today.

In this lesson you build a complete system on 2,000 people and 600 films. You start from a baseline that is harder to beat than it looks, the most watched films, and end up recommending films nobody has watched yet.

## How it works

### An almost empty table

Put the people in the rows, the films in the columns and a mark where somebody has watched something.

![The table of views](figures/matrix.en.svg)

*Filling the empty cells with a score: that is the whole problem.*

A rating from 1 to 5 stars is **explicit feedback**: clear, but almost nobody leaves one. A view, a click, a purchase are **implicit feedback**: abundant but ambiguous. An empty cell does not mean "dislikes it". It almost always means "does not know it exists".

### A vector for each person, a vector for each film

In the lesson on embeddings you represented words with vectors of numbers. Here you do the same with people and films, in the **same space**, so that a person points towards the films they like.

![People and films as arrows](figures/space.en.svg)

*Ada is close to the comedy, a little less to the cartoon, far from the horror film.*

The score is the dot product, plus a number that says how much the film is liked in general:

$$
s_{ui} = \mathbf{p}_u \cdot \mathbf{q}_i + b_i
$$

It reads: the score $s$ of person $u$ for film $i$ is the dot product of the person's vector $\mathbf{p}_u$ and the film's vector $\mathbf{q}_i$, plus the basic popularity $b_i$. With $\mathbf{p} = (2, 1)$, $\mathbf{q} = (1.5,\ 0.5)$ and $b = 0.2$ it gives $3 + 0.5 + 0.2 = 3.7$.

Nobody decides what the numbers in the vector mean: training finds them. The method is called **matrix factorisation**, because it rebuilds the large table from two small ones, one for people and one for films.

### Learning from a comparison

What do you ask the model, if you only know what was watched? A comparison. Take a film Ada has watched, a random one she has not, and ask that the first have a higher score:

$$
L = -\log \sigma\left(s_{ui} - s_{uj}\right)
$$

$i$ is the watched film, $j$ the random one and $\sigma$ is the sigmoid, which turns the difference into a number between 0 and 1. If the difference is $2$, the loss is $-\log(0.88) = 0.13$. If it is $-2$, meaning the order is wrong, it climbs to $2.13$. It is called **BPR**, *Bayesian Personalized Ranking*.

Every now and then Ada would like the "random" film, and the model is corrected wrongly. With six hundred films it happens rarely and, on average, the good signal wins.

### Measuring a list

For the exam you hide each person's last 4 views and ask the model for 10 films. **Recall@10** is the share of the hidden films that appear among those 10.

Recall, though, does not care whether the right film is first or tenth. That is what **DCG** is for: it gives each position a smaller and smaller weight.

$$
\text{DCG} = \sum_{k=1}^{10} \frac{g_k}{\log_2(k+1)} \qquad \text{NDCG} = \frac{\text{DCG}}{\text{ideal DCG}}
$$

$g_k$ is 1 if the film in position $k$ is right, 0 otherwise. The ideal DCG is that of the perfect list, with all the right films at the top: dividing by it, **NDCG** is always between 0 and 1.

![The weight of each position](figures/discount.en.svg)

*In third place a right film is worth half, in tenth less than a third.*

### And films that have just come out?

A new film has no views, so its vector has never been trained. This is **cold start**, and it applies to people who have just signed up too.

The remedy is to get the vector from the **description**: genre, length, plot, director. Two separate networks read one the person and the other the film, and meet only at the end.

![The two-tower model](figures/towers.en.svg)

*If a film has a description it has a vector, even on the day it comes out.*

It is called a **two-tower model**. It also has a practical advantage: the film vectors are computed once and stored. When a person arrives you only compute theirs and look for the nearest ones.

### Many first, then few

A model that looks at hundreds of features for each person-film pair is accurate but slow. On two million films it cannot be done. So the work is done as a funnel.

![The funnel of a recommender system](figures/funnel.en.svg)

*If a film does not pass the first cut, the accurate model will never see it.*

**Retrieval** quickly picks a few hundred candidates, for example with the two towers. **Ranking** orders them with a heavier model, usually gradient boosting or a network. At the end come the rules: remove what has already been watched, do not show ten films from the same saga.

### Clicks lie

The film at the top gets more clicks. Is it the best one, or is it just the first? The probability of a click is the product of two things:

$$
P(\text{click}) = P(\text{looks at the position}) \times P(\text{interest})
$$

If position 5 is looked at by 28% of people and gets 5 clicks out of 100, the true interest is $0.05 / 0.28 = 0.18$, not $0.05$. This effect is called **position bias**, and dividing by the probability of being seen corrects it.

## Build it

### Step 1: people, films and tastes

We create the data, so we know the truth and can check the model. Each person loves a few genres, and some films are simply better than others. `gumbel` adds some chance: sometimes we also watch something that is not quite our genre.

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

rng = np.random.default_rng(0)
USERS, ITEMS, GENRES = 2000, 600, 6
genre = rng.integers(0, GENRES, ITEMS)
quality = rng.normal(0, .6, ITEMS)                          # some films are simply better
taste = rng.dirichlet(np.full(GENRES, .4), USERS)           # each person likes a few genres
appeal = 6 * taste[:, genre] + quality + rng.normal(0, .3, (USERS, ITEMS))

def choose(scores, k):                                      # k films, the better ones more often
    noise = rng.gumbel(size=scores.shape)
    return np.argsort(-(scores + noise), axis=1)[:, :k]

watched = choose(appeal, 24)                                # what everybody watched, in order
train, valid = watched[:, :20], watched[:, 20:]             # the last 4 are the exam
seen = np.zeros((USERS, ITEMS), bool)
seen[np.arange(USERS)[:, None], train] = True
print(f"{USERS} people, {ITEMS} films, table filled at {seen.mean():.1%}")
```
```text
2000 people, 600 films, table filled at 3.3%
```

The table is 3.3% full. Real ones are often much emptier, well below 1%.

`train` holds each person's first 20 views, `valid` the last 4. The split respects time: you learn from the past and predict the future.

### Step 2: the measure and the baseline

`report` computes recall and NDCG, plus a third number: how many different films appear in at least one list.

```python
def ndcg(recommended, liked):
    """1 if the liked ones are all at the top, less if they are further down."""
    hits = [1 if r in liked else 0 for r in recommended]
    gain = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    best = sum(1 / np.log2(i + 2) for i in range(min(len(liked), len(recommended))))
    return gain / best

print("liked first:  ", round(ndcg([7, 1, 2, 3], {7}), 2))
print("liked third:  ", round(ndcg([1, 2, 7, 3], {7}), 2))
print("two out of 2: ", round(ndcg([7, 8, 2, 3], {7, 8}), 2))

def top(scores, k=10):                                      # best k, without those already seen
    return np.argsort(-np.where(seen, -np.inf, scores), axis=1)[:, :k]

def report(name, scores):
    best = top(scores)
    recall = np.mean([len(set(b) & set(v)) / len(v) for b, v in zip(best, valid)])
    quality_ = np.mean([ndcg(b, set(v)) for b, v in zip(best, valid)])
    print(f"{name:18} recall@10 {recall:.1%}   NDCG@10 {quality_:.3f}   "
          f"films ever shown {len(np.unique(best))}/{ITEMS}")

popular = np.bincount(train.ravel(), minlength=ITEMS).astype(float)
report("at random", rng.random((USERS, ITEMS)))
report("most watched", np.tile(popular, (USERS, 1)))
```
```text
liked first:   1.0
liked third:   0.5
two out of 2:  1.0
at random          recall@10 1.8%   NDCG@10 0.014   films ever shown 600/600
most watched       recall@10 4.8%   NDCG@10 0.036   films ever shown 15/600
```

Recommending the most watched to everybody almost triples recall compared with chance, from 1.8% to 4.8%, without any model. It is the baseline to beat, and in real projects people often fail to do so at the first attempt.

It has an obvious flaw: in all it shows 15 films out of 600. The others stay invisible.

Do not be alarmed by the low values. Guessing *exactly* which 4 films a person will watch, out of 600, is extremely hard. What counts here is the comparison between models, not the absolute number.

### Step 3: matrix factorisation

`Factors` is the score formula, `fit` the training loop with the comparison loss. `weight_decay` keeps the vectors small: without it, the model would learn by heart.

```python
class Factors(nn.Module):
    """A vector for each person, one for each film. The score is their dot product."""
    def __init__(self, dim=16):
        super().__init__()
        self.user, self.item = nn.Embedding(USERS, dim), nn.Embedding(ITEMS, dim)
        self.bias = nn.Embedding(ITEMS, 1)
        for e in (self.user, self.item): nn.init.normal_(e.weight, std=.1)
        nn.init.zeros_(self.bias.weight)
    def forward(self, u, i):
        return (self.user(u) * self.item(i)).sum(-1) + self.bias(i).squeeze(-1)

def fit(model, steps=1500):
    people = torch.arange(USERS).repeat_interleave(train.shape[1])
    films = torch.tensor(train.ravel())
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.3)
    for _ in range(steps):
        b = torch.randint(0, len(people), (2048,))
        u, yes, no = people[b], films[b], torch.randint(0, ITEMS, (2048,))
        loss = -F.logsigmoid(model(u, yes) - model(u, no)).mean()       # watched beats random
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (model.user.weight @ model.item.weight.T + model.bias.weight.T).numpy()

torch.manual_seed(0)
factors = Factors()
scores = fit(factors)
report("factorisation", scores)
```
```text
factorisation      recall@10 12.5%   NDCG@10 0.095   films ever shown 494/600
```

![Three systems compared](figures/scores.en.svg)

*More than twice as many films guessed, and almost the whole catalogue at work.*

Recall goes from 4.8% to 12.5%. The films shown go from 15 to 494, because now each person has their own list. We never told the model what a genre is.

### Step 4: what it has learned

If two films are liked by the same people, their vectors point in the same direction. We look for the five most similar to each film, using the cosine.

```python
v = F.normalize(factors.item.weight.detach(), dim=1)
similar = (v @ v.T).fill_diagonal_(-1)
for film in (0, 1, 2):
    near = similar[film].topk(5).indices.numpy()
    print(f"film {film} (genre {genre[film]}): most similar {near}, genres {genre[near]}")
share = (genre[similar.topk(5, dim=1).indices.numpy()] == genre[:, None]).mean()
print(f"neighbours of the same genre: {share:.0%}   by chance: {1 / GENRES:.0%}")
```
```text
film 0 (genre 5): most similar [433 343  53 135 114], genres [5 5 5 5 5]
film 1 (genre 3): most similar [211 498 480 120 411], genres [3 3 3 3 3]
film 2 (genre 3): most similar [478 498 493 486 156], genres [3 3 3 3 3]
neighbours of the same genre: 100%   by chance: 17%
```

The neighbours are **always** of the same genre, against 17% by chance. The model discovered the genres just by looking at who watched what.

This is where sections like "Because you watched..." come from: you do not need to know the person, the film they have just finished is enough. With real data the groups are less sharp, because tastes do not fall into six boxes.

### Step 5: two towers for new films

We pretend the last 100 films have just come out: we remove them from training. The film tower receives the description, which here is the genre plus four meaningless numbers.

The loss uses a trick. Take 512 person-film pairs and compute each person's score with **all** 512 films in the group. The right one is on the diagonal of the table, the others act as negative examples, for free.

```python
new = np.arange(ITEMS - 100, ITEMS)                         # 100 films nobody has watched yet
old_only = ~np.isin(train.ravel(), new)
people = torch.tensor(np.repeat(np.arange(USERS), 20)[old_only])
films = torch.tensor(train.ravel()[old_only])
described = np.hstack([np.eye(GENRES)[genre], rng.normal(size=(ITEMS, 4))])   # genre + noise
described = torch.tensor(described, dtype=torch.float32)

class TwoTowers(nn.Module):
    """One tower reads the person, the other the film's description: new films work too."""
    def __init__(self, dim=16):
        super().__init__()
        self.person = nn.Embedding(USERS, dim)
        self.film = nn.Sequential(nn.Linear(described.shape[1], 32), nn.ReLU(), nn.Linear(32, dim))
        nn.init.normal_(self.person.weight, std=.1)

torch.manual_seed(0)
towers = TwoTowers()
opt = torch.optim.AdamW(towers.parameters(), lr=.01, weight_decay=.3)
for _ in range(1500):
    b = torch.randint(0, len(people), (512,))
    table = towers.person(people[b]) @ towers.film(described[films[b]]).T     # 512 x 512
    loss = F.cross_entropy(table, torch.arange(512))        # the right film among those of others
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    cold = (towers.person.weight @ towers.film(described[new]).T).numpy()

likes = appeal[:, new] > np.quantile(appeal[:, new], .9, axis=1)[:, None]     # each one's top 10%
first = np.argsort(-cold, axis=1)[:, :10]
print("new films, liked among the 10 suggested:")
print(f"  two towers      {np.take_along_axis(likes, first, 1).mean():.0%}")
print(f"  factorisation   {likes.mean():.0%}   (it has no vector for them: as good as chance)")
```
```text
new films, liked among the 10 suggested:
  two towers      47%
  factorisation   10%   (it has no vector for them: as good as chance)
```

For each person we call "liked" the 10 new films they would enjoy most. With the two towers almost half of the suggestions are liked, 47%. Matrix factorisation knows nothing about those films and can only guess at random: 10%.

We do not reach 100% because the description gives the genre but not whether the film is good. We will find out only when somebody watches it.

### Step 6: correcting the clicks

Ten films, from the least to the most interesting, placed on the page in exactly this order: the worst at the top. `seen_place` says how many people look at each position.

```python
seen_place = 1 / np.arange(1, 11) ** 0.8                    # how many people look at each position
print("looked at, by position:", seen_place.round(2))
interest = np.array([.10, .12, .14, .16, .18, .20, .22, .24, .26, .28])       # true click rates
shown_first = np.arange(10)                                 # today's order: the worst on top
clicks = rng.binomial(100_000, seen_place * interest)
naive = clicks / 100_000
fixed = clicks / (100_000 * seen_place)                     # each click counts 1 / probability
print("true interest:      ", interest)
print("clicks / shown:     ", naive.round(3))
print("corrected:          ", fixed.round(3))
print("best film, clicks alone:", naive.argmax(), "  corrected:", fixed.argmax())
```
```text
looked at, by position: [1.   0.57 0.42 0.33 0.28 0.24 0.21 0.19 0.17 0.16]
true interest:       [0.1  0.12 0.14 0.16 0.18 0.2  0.22 0.24 0.26 0.28]
clicks / shown:      [0.101 0.068 0.058 0.051 0.051 0.047 0.047 0.045 0.044 0.044]
corrected:           [0.101 0.119 0.14  0.155 0.183 0.198 0.223 0.237 0.255 0.277]
best film, clicks alone: 0   corrected: 9
```

![Clicks and true interest](figures/position.en.svg)

*From the raw clicks the order comes out exactly backwards.*

Film 0, the least interesting, gets 10% of clicks and looks like the best. If you train on these data, the model puts it back at the top and the page stays wrong forever. After the correction the values are close to the true ones again, and film 9 wins.

In real life you do not know `seen_place`. To estimate it, you swap the order of some results for a small part of the traffic and see how much the clicks of the **same** film change in different positions.

### Step 7: leaving room for chance

A shop has twenty places in the window. Every month it fills them with the films it believes are best and learns only from those. `explore` is the share of places left to chance.

```python
def month_after_month(explore, months=8):
    """Every month the model learns only from what it showed."""
    r = np.random.default_rng(0)
    shown, liked = np.ones(ITEMS), np.full(ITEMS, .5)       # a mild initial guess
    true = 1 / (1 + np.exp(-quality * 2))                   # how much each film is really liked
    for m in range(months):
        guess = liked / shown
        place = np.argsort(-guess)[:20]                     # twenty places in the shop window
        k = int(20 * explore)                               # places left to chance
        if k:
            place[-k:] = r.choice(ITEMS, k, replace=False)
        for i in place:
            shown[i] += 50; liked[i] += r.binomial(50, true[i])
    final = np.argsort(-(liked / shown))[:20]
    return true[final].mean(), (shown > 1).sum()

for explore in (0, .1, .3):
    good, tried = month_after_month(explore, 40)
    print(f"explore {explore:3.0%}: films tried {tried:3}, liked, on average, {good:.0%}")
best = np.sort(1 / (1 + np.exp(-quality * 2)))[-20:]
print(f"the best possible 20: {best.mean():.0%}")
```
```text
explore  0%: films tried  48, liked, on average, 70%
explore 10%: films tried 101, liked, on average, 79%
explore 30%: films tried 210, liked, on average, 87%
the best possible 20: 92%
```

Without exploration it tries 48 films out of 600, settles for the first decent ones and stops at 70% approval. With three places out of ten left to chance it tries 210 and gets to 87%, close to the maximum possible, 92%.

The mechanism that blocks the first case is a **feedback loop**: the model shows what it knows, so it only knows what it shows. Exploration has a price, though, because in the meantime those random places earn less. That is why in practice few are used, and films the model is most uncertain about are often preferred to truly random ones.

Run it: `python learn.py run 34`.

## In production

### Matrix factorisation in two lines

The `implicit` library is made for implicit feedback. It wants a **sparse** table, that is a format that stores only the filled cells:

```python
import numpy as np
import implicit
from scipy.sparse import csr_matrix

rows = np.repeat(np.arange(USERS), 20)
views = csr_matrix((np.ones(train.size), (rows, train.ravel())), shape=(USERS, ITEMS))

model = implicit.als.AlternatingLeastSquares(factors=64)
model.fit(views)
films, scores = model.recommend(0, views[0], N=10)          # already watched films are left out
```

**ALS** (*Alternating Least Squares*) is another way of finding the same vectors: it holds the films still and updates the people, then does the opposite, and starts again. It is fast and copes well with large data, so much so that Spark has it too.

### The model that orders

For ranking, the gradient boosting you already know works very well. Only one thing changes: you tell it which rows belong to the same list, and it learns to order them.

```python
from lightgbm import LGBMRanker

# one row per person-film pair: score of the first stage, age of the film, hour, device...
ranker = LGBMRanker(objective="lambdarank", n_estimators=300)
ranker.fit(X, clicked, group=films_per_list)                # e.g. [100, 100, 80]: three lists
order = ranker.predict(candidates).argsort()[::-1]
```

**LambdaRank** gives more weight to the swaps that improve NDCG: correcting a mistake at the top of the list counts more than correcting one at the bottom.

The features include those the first stage cannot use: the time, the device, what the person has watched in the last few minutes. The latter come from the feature store of the streaming lesson.

### Finding neighbours quickly

With millions of films even one dot product each becomes slow. Libraries such as **FAISS** build an **index**: they divide the vectors into zones and search only the most promising ones. Every now and then a good result is missed, but the search is many times faster. It is called **approximate nearest neighbour** search, or ANN. If you already use Postgres, the pgvector extension does the same job.

### Where to start

| Situation | What to do |
|---|---|
| Few users, few data | The most popular, by category or by area |
| Thousands of users with a history | Matrix factorisation, computed every night |
| A catalogue that changes every day | Two towers, with the description of the products |
| Millions of products and a lot of traffic | Retrieval, ranking and final rules |

The lists can also be computed overnight and saved in a table: it is a batch job, it costs little and for many companies it is enough. Real time is needed when what the person did five minutes ago really changes the advice.

### The final mark comes from an A/B test

Recall and NDCG are computed on past views, born with the old system. A model that proposes new things is punished because nobody could have watched them. Use offline measures to discard bad ideas and the **A/B test** to choose among the good ones: half of the people see the old system, half the new one, and you compare what the company cares about. For example how many come back the month after, not just clicks: a sly title gets clicked and then disappoints.

## Where it breaks

**Not comparing with the most popular.** An NDCG of 0.09 says nothing by itself. Without the baseline you may celebrate a model that does worse than a chart.

**Splitting the views at random.** If views later than those of the exam end up in training, the model peeks at the future. Split by date.

**Recommending what has already been bought.** You bought a washing machine and for a month you see washing machines. Remove past purchases, except for products people buy again, such as coffee.

**Optimising clicks only.** The system learns to suggest exaggerated titles, which attract and disappoint. Add to the goal how much was watched, or whether the person came back.

**Lists that are all the same.** Ten almost identical films have an excellent score one by one, but if the first is not liked none of them is. Impose some variety in the final stage.

**Forgetting those who arrive today.** Half of the traffic may come from people never seen before. Prepare a list for them, with the most popular, and measure it separately.

## Key terms

| Term | What it means |
|---|---|
| Implicit feedback | A taste deduced from behaviour: views, clicks, purchases |
| Matrix factorisation | Rebuilding the people-products table with two tables of vectors |
| BPR | A loss that asks only for the right order between two products |
| Recall@k | The share of the right products that appears in the first k |
| NDCG | Like recall, but the first positions count more |
| Cold start | The problem of whoever, or whatever, has no history yet |
| Two-tower | Two networks, one for the person and one for the product, joined by a dot product |
| Retrieval | The quick choice of a few hundred candidates |
| Ranking | The accurate ordering of the candidates |
| Position bias | The extra clicks due only to the position |
| Feedback loop | The model learns from data it created itself |
| Exploration | Deliberately showing something uncertain, in order to learn |

## Exercise: From scores to a good list

The model gives every film a score. The pieces that turn it into a product are missing: choosing, measuring, correcting, varying.

- **`recommend`** returns the best `k` films among those not yet seen. *Hint: give the films already seen the score `-np.inf`, and at the end check that none of them has come back in.*
- **`ndcg`** measures a list, even when the films are worth different amounts, for example from 1 to 5 stars. *Hint: the ideal list is built from `gains`, not from the recommended films.*
- **`true_interest`** removes the effect of the position from the clicks. *Hint: a click in a place looked at by half of the people is worth 2.*
- **`with_variety`** limits the films of the same genre. *Hint: put the skipped ones aside. If places are left empty, a repetitive film is better than nothing.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 34
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** In a list of 5 films the right ones are in second and fourth place, and there are 2 right films in all. Compute recall@5, DCG and NDCG. *Hint: the weights of positions 1, 2 and 4 are 1, 0.63 and 0.43.*
2. **How many numbers per vector.** Repeat step 3 with `dim` equal to 2, 8, 32 and 128. Where does recall stop improving? *Hint: there are six genres. With fewer numbers than genres, something gets mixed up.*
3. **More variety.** From each person's best 50 films choose 10 with at most 4 of the same genre. How much NDCG do you lose? *Hint: go through the list in order and skip a film when its genre is already full.*
4. **Real data.** Download MovieLens 100K, a public archive of film ratings, and count as "watched" every film with at least 4 stars. Split by date and compare the most popular with matrix factorisation. *Hint: here people have histories of different lengths, so `train` can no longer be a rectangular table.*

**Done when** your model beats the most popular on data split by date, and you can say what a person sees the first time they log in.

## Check your understanding

**1. Why does an empty cell in the people-films table not mean "dislikes it"?**

- **A.** Because almost always the person has never come across that film
- **B.** Because empty cells are database errors
- **C.** Because the film may have been deleted

<details>
<summary>Answer</summary>

**A.** With implicit data you only know what was watched. That is why the model learns a comparison: the watched film must be above one picked at random.

</details>

**2. A list of 10 films contains one right film, in third position. What is the DCG?**

- **A.** 1
- **B.** 0.5
- **C.** 0.33

<details>
<summary>Answer</summary>

**B.** The weight of position 3 is 1 divided by log2(3 + 1), that is 1 divided by 2.

</details>

**3. A new film comes out and nobody has watched it yet. Which model can recommend it sensibly?**

- **A.** Matrix factorisation
- **B.** The list of the most watched
- **C.** The two-tower model

<details>
<summary>Answer</summary>

**C.** The film tower starts from the description, not from the views. The other two need somebody to have watched it already.

</details>

**4. The film in first position gets more clicks than all the others. What can you conclude?**

- **A.** That it is the favourite
- **B.** Little: the first position gets more clicks whatever you put there
- **C.** That the algorithm works well

<details>
<summary>Answer</summary>

**B.** It is position bias. Before comparing the films you have to account for how many people look at each position.

</details>

**5. Why do large systems work in two stages, retrieval and ranking?**

- **A.** Because the accurate model is too slow to go through the whole catalogue
- **B.** Because two models are always wrong less often than one
- **C.** To respect privacy

<details>
<summary>Answer</summary>

**A.** A simple model picks a few hundred candidates in a few milliseconds, the heavy one orders only those.

</details>

## Go deeper

- [Google: Recommendation Systems](https://developers.google.com/machine-learning/recommendation)
- [implicit: matrix factorization in Python](https://benfred.github.io/implicit/)
- [LightGBM: LGBMRanker](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html)

---

[← 33. Evals: testing an LLM application](../33-llm-evals/README.md) &nbsp;·&nbsp; [35. Reinforcement learning: learning by trying →](../../07-reinforcement-learning/35-rl-basics/README.md)
