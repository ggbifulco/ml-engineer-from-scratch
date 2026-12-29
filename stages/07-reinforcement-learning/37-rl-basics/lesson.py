"""Reinforcement learning: learning by trying

Nobody tells you which move is right: you try, and find out how it went. Choose between five trattorias, teach a robot to reach its charging dock without falling down the stairs, and find out how many bunches of roses to buy each evening.
https://futureintelligence.space/academy/paths/ml-engineer/rl-basics
"""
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
