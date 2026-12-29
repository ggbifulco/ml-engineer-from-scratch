"""Recommender systems: choosing what to show

Six hundred films, ten places on the screen. You build a system that learns tastes from who watched what, works for films that have just come out and is not fooled by clicks.
https://futureintelligence.space/academy/paths/ml-engineer/recommenders-ranking
"""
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

v = F.normalize(factors.item.weight.detach(), dim=1)
similar = (v @ v.T).fill_diagonal_(-1)
for film in (0, 1, 2):
    near = similar[film].topk(5).indices.numpy()
    print(f"film {film} (genre {genre[film]}): most similar {near}, genres {genre[near]}")
share = (genre[similar.topk(5, dim=1).indices.numpy()] == genre[:, None]).mean()
print(f"neighbours of the same genre: {share:.0%}   by chance: {1 / GENRES:.0%}")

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
