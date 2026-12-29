[ML Engineer from scratch](../../../README.md) / [Reinforcement learning](../README.md)

# Reinforcement learning: learning by trying

Nobody tells you which move is right: you try, and find out how it went. Choose between five trattorias, teach a robot to reach its charging dock without falling down the stairs, and find out how many bunches of roses to buy each evening.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 170 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/35-rl-basics/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/rl-basics)

## Why you need it

You have moved to a new city. Near the office there are five trattorias, and every day you have to choose where to have lunch. You have no reviews. What do you do?

You could try them all once and then always go back to the one you liked best. Or keep changing, to be sure. If you always go back to the same place you risk never finding the best one; if you always change, you often eat badly while already knowing where the food is good.

So far models learned from **examples with the right answer**: this is a cat, after this word comes this other one. Here nobody gives you the right answer. You make a choice, you receive a **mark**, and you work it out. This is **reinforcement learning**: the same way a child learns to ride a bicycle.

Today you find it in very different places: in the programs that beat the Go champions, in robots, in choosing which news to show. And you find it in language models, which after reading billions of texts are refined precisely with rewards.

In this lesson you solve three problems, from the simplest to the most realistic:

- **the trattorias**: a repeated choice, with no consequences for the next day;
- **a robot in a warehouse**: a series of moves, in which the reward comes only at the end;
- **a flower shop**: how many roses to buy tonight, knowing that some will have wilted by tomorrow.

All you need is Python, NumPy and the idea of probability. No neural networks: here everything the agent learns fits in a table you can read.

## How it works

### Explore or exploit

Back to the trattorias. Each has a probability of giving you a good lunch, which you do not know: say 45%, 55%, 70%, 50% and 60%. Every lunch is a small experiment, with two possible uses:

- **exploiting** what you already know, by going to the place that has done best so far;
- **exploring**, by going elsewhere to learn more.

The problem is called the **multi-armed bandit**, after the nickname of slot machines, "one-armed bandits": many levers, each with its hidden probability.

To measure a strategy you use the **regret**: how much you lost compared with somebody who knew the best place from day one.

$$
\text{regret} = T \cdot \mu^* - \sum_{t=1}^{T} r_t
$$

- $T$ is the number of days;
- $\mu^*$ is the probability of the best place, here 0.70;
- $r_t$ is the reward of day $t$: 1 if you ate well, 0 otherwise.

In 1,000 days the maximum expected is 700 good lunches. If you had 629, your regret is 71.

### Four strategies

**Greedy**: you try everything once, then always go where the average is highest.

**Epsilon-greedy**: as above, but one day in ten you choose at random. That small share of randomness is called $\varepsilon$ (epsilon), here 0.1.

**UCB** (*upper confidence bound*): you give each place its average **plus a bonus**, which is large if you have been there only a few times.

$$
\text{score}_a = \bar{r}_a + \sqrt{\frac{\ln t}{2\, n_a}}
$$

Here $\bar{r}_a$ is the average reward of place $a$, $n_a$ the number of visits and $t$ the day. On day one hundred, a place visited 4 times has a bonus of $\sqrt{4.6 / 8} = 0.76$, one visited 50 times only $\sqrt{4.6 / 100} = 0.21$. It is reasoned optimism: "until I know you well, I give you credit".

**Thompson sampling**: for each place you imagine a plausible value, given the lunches so far, and go where the imagined one is highest. With 2 good lunches out of 3 the plausible values range from 25 to 90%, so sometimes you go back. With 20 good out of 50 they are between 30 and 50%, and you hardly ever go back.

### When choices have consequences

The trattorias do not care where you ate yesterday. But almost all interesting problems are different: the move you make now changes the situation you will find yourself in later.

![The cycle: act, see what happens, act again](figures/loop.en.svg)

*The agent sees only the state and the reward. It does not know the rules of the environment.*

You need six words, and then the vocabulary is complete.

- The **agent** is the one deciding. The **environment** is everything else.
- The **state** is the current situation: for the robot, the cell it is in.
- The **action** is what it can do: up, down, left, right.
- The **reward** is a number that arrives after each action. It can be negative.
- The **policy** is the rule saying which action to take in each state. It is what we want to learn.

An **episode** is a whole game, from start to finish.

### The warehouse

Here is the robot's environment. It has to reach the charging dock. Every move costs 1 battery point, the dock is worth 10, falling down the stairs costs 30.

![The warehouse: the short route passes next to the stairs](figures/map.en.svg)

*The two possible routes, from the robot to the charging dock.*

The floor is wet: one time in ten the wheels slip, and the robot moves in a random direction. So the shortest route, which runs along the stairs, is also the most dangerous.

This is where the real difficulty of reinforcement learning begins. The big reward comes **at the end**. If the robot falls on the sixth move, which of the six was the wrong one?

### What a future reward is worth

First step: deciding how much distant rewards count. You multiply each reward by a factor $\gamma$ (gamma) for every move of waiting:

$$
G = r_1 + \gamma\, r_2 + \gamma^2\, r_3 + \gamma^3\, r_4 + \dots
$$

- $r_1$ is the reward of the next move, $r_2$ that of the one after;
- $\gamma$ is the **discount**, a number between 0 and 1;
- $G$ is the **return**: everything that awaits you, seen from now.

![How much a future reward of 1 is worth today](figures/discount.en.svg)

*With gamma 0.95 a reward twenty moves away counts for about a third.*

With the short route and a dry floor, the robot makes 6 moves at −1 and the seventh takes it to the dock. With $\gamma = 0.95$ the six costs are worth −5.3 in all, and the 10 final points are worth $0.95^6 \times 10 = 7.35$. The return is about **2.1**. You will find this number again in the code.

With a low $\gamma$ the agent is impatient and sees only the immediate reward. With $\gamma$ close to 1 it looks far ahead, but learns more slowly.

### The idea that solves everything: Bellman

Let us call the **value** of a cell, $V(s)$, the return you can expect starting from there and playing well. If you knew the value of every cell, choosing would be easy: go towards the one worth most.

How do you compute it? By looking **one step ahead only**:

$$
V(s) = \max_a \; \mathbb{E}\big[\, r + \gamma\, V(s') \,\big]
$$

- $s$ is the cell you are in, $s'$ the one you land in;
- $r$ is the reward of the move;
- $\mathbb{E}$ is the average over the possible cases, because you may slip;
- $\max_a$ means "with the best move".

In words: **a position is worth the reward of the next move, plus whatever the place you land in is worth**. It is like asking for directions: you do not need to know the whole route, only how far it is from the next crossroads.

![The value of each cell on a wet floor, and the best move](figures/values.en.svg)

*The lighter the cell, the more it is worth. The numbers come from the code of step 3.*

Let us check the cell above the dock. With the move "down" you get there 92.5% of the time (90% plus a quarter of the 10% of slips). The other three directions have 2.5% each:

$$
0.925 \times 10 + 0.025 \times (6.7 + 5.7 + 8.3) = 9.8
$$

The three numbers in brackets are $-1 + 0.95$ times the value of the cell you end up in: 8.1 above, 7.1 to the left, 9.8 if you bump into the wall and stay there.

### Learning without the map: Q-learning

To use that formula you must know **in advance** how slippery it is and where the moves lead. Usually you do not.

**Q-learning** does without. It keeps a table $Q(s, a)$: how much it is worth to take action $a$ in state $s$. At first it is full of zeros. After every move it corrects a single entry:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \big[\, r + \gamma \max_{a'} Q(s', a') - Q(s, a) \,\big]
$$

- $r + \gamma \max_{a'} Q(s', a')$ is what the experience just made suggests: reward plus value of the place you ended up in;
- the bracket is the **surprise**, that is, the difference between what happened and what you expected;
- $\alpha$ is the learning rate, here 0.1: you correct only a tenth of the surprise.

Let us follow it. The first time the robot reaches the dock, the entry "above the dock, down" goes from 0 to $0 + 0.1 \times (10 - 0) = 1$. The second time it goes to $1 + 0.1 \times (10 - 1) = 1.9$. Now that cell is worth something, and next time whoever arrives **in the cell before** gets an update too: $-1 + 0.95 \times 1.9 = 0.8$.

The final reward travels back one cell at a time, game after game. That is how the question "which move was the right one?" gets answered.

## Build it

### Step 1: five trattorias, four strategies

We simulate 500 lives in parallel, each 1,000 days long. `good` counts the good lunches and `visits` the visits, with one row per life and one column per trattoria. Every strategy receives only these two numbers: it does not see the true probabilities, `liked`.

In `thompson`, `rng.beta` draws a plausible value for a probability, given the successes and failures seen so far.

```python
import numpy as np
rng = np.random.default_rng(0)

liked = np.array([0.45, 0.55, 0.70, 0.50, 0.60])           # five trattorias: chance of a good lunch
def lunches(choose, days=1000, lives=500):
    """Many lives in parallel. Returns how often, day by day, each life ate at the best place"""
    good, visits = np.zeros((lives, 5)), np.zeros((lives, 5))
    best, everyone = np.zeros(days), np.arange(lives)
    for day in range(days):
        a = choose(good, visits, day)
        good[everyone, a] += rng.random(lives) < liked[a]  # the reward: 1 if the lunch was good
        visits[everyone, a] += 1
        best[day] = (a == 2).mean()
    return best, (good.sum(1) / days).mean()

def mean(good, visits): return good / np.maximum(visits, 1)
def greedy(good, visits, day):                             # try each once, then always the best
    return np.full(len(good), day) if day < 5 else mean(good, visits).argmax(1)
def epsilon_greedy(good, visits, day, epsilon=0.1):        # one day in ten, at random
    at_random = rng.random(len(good)) < epsilon
    return np.where(at_random, rng.integers(5, size=len(good)), greedy(good, visits, day))
def ucb(good, visits, day):                                # a bonus for places rarely visited
    if day < 5: return np.full(len(good), day)
    return (mean(good, visits) + np.sqrt(0.5 * np.log(day) / visits)).argmax(1)
def thompson(good, visits, day):                           # imagine plausible values, take the best
    return rng.beta(good + 1, visits - good + 1).argmax(1)

for choose in (greedy, epsilon_greedy, ucb, thompson):
    best, reward = lunches(choose)
    print(f"{choose.__name__:15s} good lunches {reward:.1%}   best place, last day {best[-1]:.0%}")
```
```text
greedy          good lunches 62.9%   best place, last day 54%
epsilon_greedy  good lunches 66.3%   best place, last day 84%
ucb             good lunches 65.9%   best place, last day 88%
thompson        good lunches 67.0%   best place, last day 93%
```

![How many people, day by day, choose the best trattoria](figures/bandits.en.svg)

*Average of 1,500 simulated lives.*

Greedy stops early: almost half of the people stay in a mediocre place **for ever**, because they caught the best one on a bad day. Epsilon-greedy almost always finds the right one, but keeps wasting one lunch in ten even after a thousand days.

Thompson wins: 67 good lunches out of 100, against a maximum of 70. It explores a lot at the start and stops by itself when it is no longer needed.

### Step 2: the warehouse

The map is a list of rows. `arrive` says where a move leads, what it earns and whether the game ends. `step` adds the slipping. As a reference point we make the robot move at random.

```python
MAP = ["..#...",                                           # # shelf, D charging dock
       "......",
       "......",
       ".SSSSD"]                                           # S stairs: the robot falls and breaks
ROWS, COLS, START = 4, 6, (3, 0)
MOVES = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}
ARROWS = list(MOVES)

def arrive(cell, arrow):
    """Where a move leads, what it earns, whether it ends there"""
    r, c = cell[0] + MOVES[arrow][0], cell[1] + MOVES[arrow][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or MAP[r][c] == "#": r, c = cell           # a bump
    if MAP[r][c] == "D": return (r, c), 10, True
    if MAP[r][c] == "S": return (r, c), -30, True
    return (r, c), -1, False                               # every move uses up some battery

def step(cell, arrow, slip=0.1):                           # on a wet floor it may go anywhere
    return arrive(cell, ARROWS[rng.integers(4)] if rng.random() < slip else arrow)

def play(policy, slip=0.1, limit=100):
    cell, total = START, 0
    for _ in range(limit):
        cell, reward, end = step(cell, policy(cell), slip)
        total += reward
        if end: break
    return total, MAP[cell[0]][cell[1]]

def report(name, policy, games=5000):
    out = [play(policy) for _ in range(games)]
    where = [place for _, place in out]
    print(f"{name:22s} average reward {np.mean([t for t, _ in out]):6.1f}"
          f"   dock {where.count('D') / games:4.0%}   stairs {where.count('S') / games:4.0%}")

report("moves at random", lambda cell: ARROWS[rng.integers(4)])
```
```text
moves at random        average reward  -38.5   dock   2%   stairs  98%
```

At random it falls down the stairs 98 times out of 100. There is work to do.

### Step 3: the perfect solution, if you know the rules

`look_ahead` is the right-hand side of the Bellman equation: it averages over the possible slips. `value_iteration` starts from values that are all zero and applies the formula to every cell, 200 times. In each round the information about the dock spreads by one cell.

```python
CELLS = [(r, c) for r in range(ROWS) for c in range(COLS) if MAP[r][c] == "."]

def look_ahead(V, cell, arrow, slip, gamma):               # Bellman: reward now + value of later
    total = 0
    for a in ARROWS:
        chance = (1 - slip) * (a == arrow) + slip / 4
        new, reward, end = arrive(cell, a)
        total += chance * (reward + (0 if end else gamma * V[new]))
    return total

def value_iteration(slip, gamma=0.95, turns=200):
    V = dict.fromkeys(CELLS, 0.0)
    for _ in range(turns):
        V = {cell: max(look_ahead(V, cell, a, slip, gamma) for a in ARROWS) for cell in CELLS}
    return V, {cell: max(ARROWS, key=lambda a: look_ahead(V, cell, a, slip, gamma))
               for cell in CELLS}

def show(policy):
    for r in range(ROWS): print("  ", *[policy.get((r, c), MAP[r][c]) for c in range(COLS)])

for slip in (0.0, 0.1):
    V, best = value_iteration(slip)
    print(f"slippery {slip:.0%}: value of the start {V[START]:.1f}")
    show(best)
report("best possible", best.get)
```
```text
slippery 0%: value of the start 2.1
   v v # v v v
   v v v v v v
   > > > > > v
   ^ S S S S D
slippery 10%: value of the start -2.0
   > v # > > v
   > > > > > v
   ^ > > > > v
   ^ S S S S D
best possible          average reward   -0.1   dock  97%   stairs   3%
```

Read the arrows starting from the robot, bottom left.

- **Dry floor**: it goes up one row and then straight on, right along the stairs. The value of the start is 2.1, exactly the number computed by hand.
- **Wet floor**: it goes up **two** rows and takes the long way round. Two extra moves, in exchange for a much smaller risk. Nobody wrote "stay away from the stairs": it comes out of the sums.

Even playing perfectly, 3 times in 100 you fall: there is a staircase right next to the start, and nobody can avoid slipping on the first move.

### Step 4: Q-learning

Now we take the map away. `q_learning` receives only `step`: it tries a move, sees where it ends up and corrects one entry of the table. One move in ten is random, as with the trattorias.

```python
def q_learning(episodes, epsilon=0.1, alpha=0.1, gamma=0.95, env=step):
    """Learns the value of every move in every cell, just by trying"""
    Q = {cell: dict.fromkeys(ARROWS, 0.0) for cell in CELLS}
    history = []
    for _ in range(episodes):
        cell, total = START, 0
        for _ in range(100):
            greedy = max(Q[cell], key=Q[cell].get)
            arrow = ARROWS[rng.integers(4)] if rng.random() < epsilon else greedy
            new, reward, end = env(cell, arrow)
            target = reward + (0 if end else gamma * max(Q[new].values()))
            Q[cell][arrow] += alpha * (target - Q[cell][arrow])          # one step towards it
            cell, total = new, total + reward
            if end: break
        history.append(total)
    return Q, history

for episodes in (50, 200, 1000, 5000):
    Q, history = q_learning(episodes)
    report(f"after {episodes} attempts", lambda cell: max(Q[cell], key=Q[cell].get))
show({cell: max(Q[cell], key=Q[cell].get) for cell in CELLS})
```
```text
after 50 attempts      average reward  -67.0   dock  11%   stairs  65%
after 200 attempts     average reward   -0.2   dock  97%   stairs   3%
after 1000 attempts    average reward   -0.3   dock  96%   stairs   4%
after 5000 attempts    average reward   -0.1   dock  97%   stairs   3%
   v v # v v v
   > > > > > v
   ^ ^ > > > v
   ^ S S S S D
```

![Learning by trying: average of 30 robots](figures/learning.en.svg)

*Each point is the average of 15 consecutive games.*

After 50 attempts it is still a disaster, after 200 it plays almost like the perfect solution, **without anybody having explained the rules**. It found the long way round by itself.

Notice the blue line in the chart: it stays a little below the maximum. During training one move in ten is random, and now and then it falls because of exploration. The results printed above, instead, have no random moves.

### Step 5: careful what you ask for

The robot learns slowly at first, because the reward is far away. It is natural to encourage it: 5 points whenever it gets closer.

```python
def to_dock(cell): return abs(cell[0] - 3) + abs(cell[1] - 5)            # moves still needed

def encouraging(cell, arrow):                              # "5 points whenever it gets closer!"
    new, reward, end = step(cell, arrow)
    return new, reward + 5 * (to_dock(new) < to_dock(cell)), end

Q, history = q_learning(5000, env=encouraging)
print(f"score by its own count: {np.mean(history[-500:]):.0f} points a game")
report("what really happens", lambda cell: max(Q[cell], key=Q[cell].get))
cell, tour = START, []
for _ in range(14):
    tour.append(max(Q[cell], key=Q[cell].get))
    cell, _, _ = step(cell, tour[-1], slip=0)
print("its moves:", *tour)
```
```text
score by its own count: 110 points a game
what really happens    average reward  -56.6   dock  63%   stairs   5%
its moves: ^ ^ > > > > > v ^ v ^ v ^ v
```

By its own count it is doing great: 110 points a game. In reality it is worse than moving at random.

Look at the moves: it arrives next to the dock, and then `^ v ^ v ^ v`. It moves away and comes back, cashing in 5 points every time. Entering the dock would end the game, and the income.

It is called **reward hacking**, and it is not a fault of the algorithm: it maximised exactly what we asked for. One remedy, here, is to take 5 points away when it moves further off: then going back and forth no longer earns anything.

### Step 6: the flower shop

Let us move to a real problem. Every evening you decide how many bunches of roses to order. They sell for 10 euros and cost 4, but every delivery costs 8 euros. On average 4 customers come each day, and one unsold bunch in five wilts.

- **State**: the bunches left in the fridge, from 0 to 15.
- **Action**: how many to order.
- **Reward**: the day's profit.

The algorithm is the same as before, only the table changes. Exploration starts very high and comes down little by little.

```python
SPACE = 15                                                 # bunches of roses that fit in the fridge
def day(stock, order):
    """Order in the evening, sell the next day. Returns the new stock and the profit"""
    stock = min(stock + order, SPACE)
    sold = min(stock, rng.poisson(4))
    left = stock - sold
    wilted = rng.binomial(left, 0.2)                       # one in five does not last
    return left - wilted, 10 * sold - 4 * order - 8 * (order > 0)        # 8 euros per delivery

def profit(rule, days=20_000):
    stock, total = 0, 0
    for _ in range(days):
        stock, gain = day(stock, rule(stock))
        total += gain
    return total / days

Q, stock = np.zeros((SPACE + 1, SPACE + 1)), 0             # Q[bunches left, bunches ordered]
for t in range(400_000):
    alpha, epsilon = 0.1 * 0.99999 ** t, max(0.05, 1 - t / 100_000)
    order = rng.integers(SPACE + 1 - stock) if rng.random() < epsilon \
        else Q[stock, :SPACE + 1 - stock].argmax()
    new, gain = day(stock, order)
    Q[stock, order] += alpha * (gain + 0.95 * Q[new, :SPACE + 1 - new].max() - Q[stock, order])
    stock = new
learned = [int(Q[s, :SPACE + 1 - s].argmax()) for s in range(SPACE + 1)]
print("bunches left   ", *[f"{s:2d}" for s in range(SPACE + 1)])
print("bunches to buy ", *[f"{o:2d}" for o in learned])
print(f"always 4 a day {profit(lambda s: min(4, SPACE - s)):.2f} euros,",
      f"back to 6 every evening {profit(lambda s: max(6 - s, 0)):.2f},",
      f"learned {profit(lambda s: learned[s]):.2f}")
```
```text
bunches left     0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
bunches to buy  11  9  8  0  0  0  0  0  0  0  0  0  0  1  1  0
always 4 a day 11.95 euros, back to 6 every evening 13.22, learned 15.47
```

![The rule the florist discovered: wait, then fill up](figures/florist.en.svg)

*On the left the rule learned, on the right what it earns compared with two simple rules.*

The rule is readable: **as long as you have at least 3 bunches do not order, then fill up**, to about 11. This way the delivery is paid once every two or three days. It earns 15.47 euros a day, against 13.22 for somebody who brings the fridge back to 6 bunches every evening: 17% more.

The 1s at the end of the row, with 13 and 14 bunches left, make no sense. The shop almost never ends up in those situations, so the table has very little experience of them. An agent is reliable only **where it has already been**.

Run it: `python learn.py run 35`.

## In production

### The most used is the simplest

In companies the reinforcement learning you meet most often is the **bandit**: which headline to show, which subject line to give an email, which offer to make. Today's choice does not change tomorrow's, and the mark arrives quickly.

Thompson sampling needs two counters per option. The whole "model" is here:

```python
import random

opened = {"Your order is on its way": 0, "Good news about your parcel": 0, "Tracking details inside": 0}
ignored = dict.fromkeys(opened, 0)

def choose():
    return max(opened, key=lambda s: random.betavariate(opened[s] + 1, ignored[s] + 1))

def record(subject, was_opened):           # to be called when the answer is known, not before
    (opened if was_opened else ignored)[subject] += 1

subject = choose()
record(subject, was_opened=True)
print(subject, opened)
```

If the best choice depends on **who** is in front of you, you move to **contextual bandits**: instead of one average per option, a small model that predicts the reward from the person's characteristics.

A better known alternative is the **A/B test**: you split people in half, wait, then choose. The bandit wastes less, because it moves people towards the best option straight away. The A/B test gives a cleaner measure of **how much** better it is. If the decision is important and final, the A/B test is better.

### Which tool for which problem

| Situation | What to use |
|---|---|
| The consequences are visible at once, few options | Bandit |
| As above, but it depends on the person | Contextual bandit |
| Moves in sequence, known rules, few states | Value iteration, or an optimisation algorithm |
| Moves in sequence, unknown rules, few states | Q-learning with a table |
| Endless states: images, sensors, texts | Reinforcement learning with neural networks |
| You already have thousands of examples of right moves | Learning from those, without reinforcement learning |

The last row is worth more than all the others. Reinforcement learning needs a huge number of attempts: if you already know the right answer, teach it directly.

### A simulator first

The florist cannot get it wrong for 400,000 evenings. Training is done in a **simulator**, a program that imitates the world, like our `day` function. But the agent becomes good **in the simulator**, faults included: if the real customers are 6 and not 4, its rule is wrong.

A careful path has four stages:

1. build the simulator from historical data, and check that it reproduces the past;
2. train the agent while varying the simulator's parameters: 3, 4, 5, 6 customers;
3. let it work "in the shadow": it proposes, but a person still decides, and you compare;
4. let it decide within fixed limits, for example never more than 12 bunches.

And always compare it with a **simple rule**. If "back to 6 every evening" earns almost the same, keep that: everybody understands it.

### Record the probability with which you chose

If one day you want to evaluate a new rule using old data, you will need to know, for every past choice, **how likely it was** to be made. Save state, action, reward and probability. Adding it later is impossible.

### And language models?

The words are the same. The state is the text written so far, the action is the next token, the episode is the whole answer, the reward comes at the end: was the solution right? Did a person prefer it? And reward hacking is identical: if you reward answers that **look** convincing, the model learns to look convincing.

## Where it breaks

**The reward does not say what you want.** "Get closer" is not "arrive". Before starting the training ask yourself: what is the laziest or craftiest way of getting this score? Then watch the agent play, not just the curve.

**You stop exploring too early.** The curve flattens and it looks as if learning has finished. Maybe it is just stuck, like somebody who always goes back to the same trattoria.

**You evaluate the agent while it explores.** Some of the moves are random, so the score is lower than the real one. Play separate games with $\varepsilon = 0$.

**The state does not contain what is needed.** If three times as much is sold on Saturdays and the state is only the number of bunches, the agent cannot learn it. Ask yourself what a person in its place would want to know.

**A single run, a single seed.** In reinforcement learning luck weighs a lot: with a different draw the same 50 attempts gave a robot that was already good. Repeat with at least 5 seeds.

**You use reinforcement learning where a formula is enough.** For many problems of stock, shifts and routes there are exact algorithms, faster and with guarantees.

## Key terms

| Term | What it means |
|---|---|
| Agent and environment | The one deciding, and everything around it |
| State | The current situation, with the information needed to decide |
| Reward | The number that arrives after each action |
| Policy | The rule that gives each state an action |
| Episode | A whole game |
| Explore and exploit | Trying new things, or using what already works |
| Multi-armed bandit | A repeated choice that does not change the future situation |
| Regret | How much was lost compared with the best choice |
| Discount (gamma) | How much a distant reward counts |
| Return | The discounted sum of future rewards |
| Value of a state | The expected return starting from there and playing well |
| Bellman equation | Value = reward now + discounted value of later |
| Q-learning | Learning the value of each action from experience |
| Reward hacking | Getting the score without doing what was wanted |

## Exercise: Decide, get it wrong, correct

The bricks of reinforcement learning, small enough to check by hand.

- **`ucb_choice`** chooses between several options, giving a bonus to those rarely tried. *Hint: options never tried come before all the others.*
- **`discounted_return`** sums up a game in one number. *Hint: start from the last reward and go back: `G = r + gamma * G`.*
- **`value_iteration`** computes how much each state is worth when the rules are known. *Hint: in each round use the values of the previous round for all the states.*
- **`q_update`** corrects one entry of the table after a move. *Hint: if the game is over, the future is worth zero.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 35
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** An entry of $Q$ is worth 2. The robot makes that move, receives −1 and ends up in a cell whose best action is worth 6. With $\alpha = 0.1$ and $\gamma = 0.95$, what is it worth afterwards? *Hint: the surprise is $-1 + 5.7 - 2$.*
2. **An impatient robot.** Repeat step 3 on the wet floor with `gamma=0.5`. Does it give up the long way round? *Hint: a reward of 10 in six moves is worth 0.16 today, but a fall is a threat that may come on the very next move.*
3. **The trattoria that changes cook.** On day 500 the best becomes the worst. Which strategy notices first? *Hint: inside `lunches`, change `liked` halfway. Then try making it "forget" the old lunches, multiplying `good` and `visits` by 0.99 every day.*
4. **The florist on Saturdays.** One day in seven there are 12 customers on average. Add the day of the week to the state and measure how much more is earned. *Hint: `Q` becomes a three-dimensional table, and `SPACE` needs to be larger.*

**Done when** you have chosen a repeated decision you know well, written state, actions and reward on a sheet of paper, found at least one crafty way of cheating that reward, and have an agent that beats in simulation the simple rule you would use today, over five different seeds.

## Check your understanding

**1. How is reinforcement learning different from learning from examples with the right answer?**

- **A.** It always uses larger neural networks
- **B.** It receives a mark for what it did, not the move it should have made
- **C.** It needs no data at all

<details>
<summary>Answer</summary>

**B.** It knows it went badly, but not what it should have done. That is why it has to try.

</details>

**2. The strategy "try every trattoria once, then always go to the best one" gets stuck on the wrong one almost one time in two. Why?**

- **A.** One lunch says little, and it never goes back to check
- **B.** The trattorias change over time
- **C.** Five trattorias are too many

<details>
<summary>Answer</summary>

**A.** If you catch the best one on a bad day, without exploration you never find out.

</details>

**3. What does the Bellman equation say?**

- **A.** The reward always grows over time
- **B.** The value of a position is the reward of the next move plus the discounted value of where you land
- **C.** The best move is the one with the highest immediate reward

<details>
<summary>Answer</summary>

**B.** This way there is no need to look all the way to the end: it is enough to know what the next step is worth.

</details>

**4. You give the robot 5 points each time it gets closer to the dock, and it goes back and forth without ever arriving. What is the problem?**

- **A.** It learned badly, more training is needed
- **B.** The reward describes something different from what you wanted
- **C.** The floor is too slippery

<details>
<summary>Answer</summary>

**B.** The robot does exactly what you pay for. More training only makes it better at exploiting the mistake.

</details>

**5. When is a bandit enough, without Q-learning?**

- **A.** When today's choice does not change tomorrow's situation
- **B.** When there are more than two actions
- **C.** When the reward is a negative number

<details>
<summary>Answer</summary>

**A.** Choosing a trattoria does not change the others. Buying roses does change tomorrow's fridge.

</details>

## Go deeper

- [Sutton & Barto: Reinforcement Learning, An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- [OpenAI Spinning Up: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
- [DeepMind: Specification gaming](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)

---

[← 34. Recommender systems: choosing what to show](../../06-language-models-and-recommendations/34-recommenders-ranking/README.md) &nbsp;·&nbsp; [36. Reinforcement learning with neural networks →](../36-deep-rl/README.md)
