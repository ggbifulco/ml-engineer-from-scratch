[ML Engineer from scratch](../../../README.md) / [Reinforcement learning](../README.md)

# Reinforcement learning with neural networks

A broom balanced on a cart, and a neural network that learns not to let it fall. Build DQN, policy gradient and PPO, then teach the agent a person's tastes from 300 comparisons: the same idea used to refine LLMs.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 190 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/07-reinforcement-learning/36-deep-rl/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ml-engineer/deep-rl)

## Why you need it

Try balancing a broom on the palm of your hand. At first it falls at once. After a while you manage, and if somebody asks how you do it you cannot explain: "I move my hand where it is needed".

In the previous lesson the agent kept everything in a **table**, with one row for each situation. The warehouse had 18 free cells, the florist's fridge 16 levels. Here that is impossible. The broom may be leaning by 1 degree, by 1.01, by 1.013: the situations are endless, and none ever repeats itself exactly.

You need something that, faced with a state never seen, can answer **by similarity**. Neural networks do exactly this. Reinforcement learning plus neural networks is called **deep reinforcement learning**.

![The broom on its cart, and the four numbers the agent sees](figures/broom.en.svg)

*The dashed line is the vertical: the lean is measured from there.*

The broom stands on a cart. Fifty times a second the agent sees four numbers and chooses: push right or push left. The game ends if the broom leans more than 12 degrees, if the cart leaves the track, or after 10 seconds: in that case it has won.

It is the problem everybody starts with, and it is enough to show how these algorithms really work, faults included. In this lesson you:

- build the physics of the broom, in twenty lines;
- train three algorithms: **DQN**, **REINFORCE** and **PPO**;
- find out what happens when the real world is slightly different from the simulator;
- teach the agent something no formula says, **what a person likes**, which is the bridge to language models.

You need the previous lesson, the training loop in PyTorch and cross-entropy.

## How it works

### The reward, and what "value" means

We keep the simplest possible reward: **−1 when the broom falls, 0 at every other moment**. With the discount $\gamma = 0.99$, a fall in $k$ decisions is worth today

$$
V = -0.99^{\,k}
$$

So the value can be read as an alarm. If it is −1 it is falling right now. If it is −0.6 the fall is expected in 50 decisions, that is, in one second. If it is 0 no fall is in sight.

### First road: a network in place of the table

**DQN** (*deep Q-network*) is the Q-learning you know, with a network that receives the four numbers and answers with two: how much pushing left is worth and how much pushing right. In place of correcting one entry there is a loss, the squared error against what Bellman suggests:

$$
\text{loss} = \Big( r + \gamma \max_{a'} Q_{\text{slow}}(s', a') - Q(s, a) \Big)^2
$$

Compared with the table there are two additions, born because networks are more fragile.

- **The diary** (*replay buffer*). The agent writes every experience in a notebook and studies 128 lines picked at random. If it studied only the last moments, all alike, it would forget the rest.
- **The slow copy** (*target network*). The target in the formula contains the network itself: it is like aiming at a target that moves every time you do. So it is computed with a second network, $Q_{\text{slow}}$, which follows the first by 1% at a time.

### Second road: learning the move directly

DQN learns how much moves are worth, and then chooses the best. But the step can be skipped: a network that receives the state and gives **the probability of each move**. It is the policy, written as a network.

How is it trained, if we do not know the right move? You play, look at how it went, and then:

- moves followed by something good become **more likely**;
- those followed by something bad **less likely**.

$$
\text{loss} = -\,\frac{1}{N}\sum_{t} \ln \pi(a_t \mid s_t) \cdot G_t
$$

- $\pi(a_t \mid s_t)$ is the probability the policy gave to the move made;
- $G_t$ is the return: everything that happened afterwards, discounted;
- $N$ is the number of moves.

Take $G_t$ away and you recognise cross-entropy: it is as if the move made were "the right answer". $G_t$ gives it a weight. With $G = 0$ (no fall) nothing changes. With $G = -0.9$ (it fell shortly after) the sign flips, and that move is discouraged.

This is the **policy gradient**, and the simplest version is called **REINFORCE**. It is honest but crude: if the broom falls, the blame goes to **all** the moves of the last moments, even those that were about to save it.

### Third road: an actor and a critic

To assign blame more precisely you need a second opinion. Two networks are used:

- the **actor** chooses the moves: it is the policy;
- the **critic** looks at the situation and says how much it is worth, $V(s)$.

![The critic judges the position before and after the move](figures/surprise.en.svg)

*The shorter the bar, the further away the fall.*

The move is judged by the **surprise**: what the situation was before, what it is now.

$$
\delta_t = r_t + \gamma\, V(s_{t+1}) - V(s_t)
$$

If you go from −0.5 to −0.2 without falling, the surprise is $0 + 0.99 \times (-0.2) + 0.5 = +0.30$. Better than expected: that move should be made more often, even though the broom is still in danger. Adding up the surprises of the following moments, more and more discounted, gives the **advantage**.

### PPO's brake

One waste is left. REINFORCE uses each game for a single update, then throws it away: after the update the policy has changed, and those data describe how it played **before**.

**PPO** (*proximal policy optimization*) rereads the same data several times, here eight, but with a brake. For each move it computes how much its probability has changed:

$$
\rho = \frac{\pi_{\text{new}}(a \mid s)}{\pi_{\text{old}}(a \mid s)}
\qquad
\text{gain} = \min\big(\rho A,\; \text{clip}(\rho,\, 0.8,\, 1.2)\, A\big)
$$

$A$ is the advantage, and $\text{clip}$ holds $\rho$ between 0.8 and 1.2.

![PPO's brake, for a move that went well](figures/clip.en.svg)

*With an advantage of 1. In grey, what would happen without the brake.*

If a good move had probability 0.60 and now has 0.75, the ratio is 1.25: beyond 1.2 nothing more is gained, so the network stops pushing in that direction. **Many small steps, instead of a big risky one.**

PPO is robust and forgiving, which is why it has become the starting choice in a great many projects, from robots to language models.

## Build it

### Step 1: the broom

`Brooms` simulates many brooms together, so experience is collected faster. The three lines in the middle are the laws of physics for a pole on a cart: from a push they derive the two accelerations. You do not need to understand them to follow the rest, and we do not even tell the agent.

`step` returns the situation after the move, who has fallen and who has finished the game. `seconds` is our mark: how many seconds the broom stays up, on average over 100 games.

```python
import numpy as np, torch
from torch import nn
torch.manual_seed(0); torch.set_num_threads(1)

class Brooms:
    """Many brooms, each standing on its own cart. State: position, speed, lean, turning speed"""
    def __init__(self, n, delay=0, seed=0):
        self.n, self.half, self.rng = n, 0.5, np.random.default_rng(seed)
        self.s, self.age = self.fresh(n), np.zeros(n, int)
        self.past = [self.s] * (delay + 1)
    def fresh(self, n): return self.rng.uniform(-0.05, 0.05, (n, 4))
    def look(self): return self.past[0]                    # a slow camera shows the past
    def step(self, push_right):
        x, v, a, w = self.s.T
        force = np.where(push_right, 10.0, -10.0)          # newtons, to the right or to the left
        pull = (force + 0.1 * self.half * w ** 2 * np.sin(a)) / 1.1
        turn = (9.8 * np.sin(a) - np.cos(a) * pull) / (
            self.half * (4 / 3 - 0.1 * np.cos(a) ** 2 / 1.1))
        push = pull - 0.1 * self.half * turn * np.cos(a) / 1.1
        self.s = np.c_[x + 0.02 * v, v + 0.02 * push, a + 0.02 * w, w + 0.02 * turn]
        self.age += 1
        fell = (abs(self.s[:, 0]) > 2.4) | (abs(self.s[:, 2]) > 0.21)    # off the track, or 12 deg
        done, after = fell | (self.age >= 500), self.s.copy()
        self.s[done], self.age[done] = self.fresh(done.sum()), 0
        self.past = [*self.past[1:], self.s]
        return after, fell, done                           # 50 decisions a second, 10 seconds

def seconds(policy, delay=0, n=100):
    """How long the broom stays up, on average, over 100 games"""
    env, up, alive = Brooms(n, delay, seed=99), np.zeros(n), np.ones(n, bool)
    for _ in range(500):
        up += alive
        alive &= ~env.step(policy(env.look()))[2]
    return up.mean() / 50

coin = np.random.default_rng(1)
print(f"at random                    {seconds(lambda s: coin.random(len(s)) < 0.5):5.2f} seconds")
print(f"push towards where it leans  {seconds(lambda s: s[:, 2] > 0):5.2f} seconds")
```
```text
at random                     0.44 seconds
push towards where it leans   0.83 seconds
```

At random, the broom lasts less than half a second. Even the most obvious idea, pushing towards the side it leans to, does not get to one second: it overcorrects and makes it swing.

### Step 2: DQN

The loop is that of Q-learning: look, choose (sometimes at random), write in the diary, study. The mark is printed ten times during the training, which lasts 24,000 decisions: **8 minutes** of practice with the broom.

The list `F` marks the falls, and `torch.where` puts −1 as the target in those cases. We repeat it with two seeds.

```python
def network(out):
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, out))
SCALE = torch.tensor([0.4, 0.5, 5.0, 0.5])                 # bring the four numbers near 1
def seen(states): return torch.as_tensor(np.asarray(states), dtype=torch.float32) * SCALE
def surest(net):                                           # a policy without random moves
    return lambda s: net(seen(s)).argmax(1).numpy() == 1

def dqn(diary=30_000, slow=0.01, steps=3000, n=8, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    env, Q, old, curve = Brooms(n, seed=seed), network(2), network(2), []
    old.load_state_dict(Q.state_dict())
    opt = torch.optim.Adam(Q.parameters(), 1e-3)
    S, A, N, F = np.zeros((diary, 4)), np.zeros(diary, int), np.zeros((diary, 4)), np.zeros(diary)
    for t in range(steps):
        s, epsilon = env.s.copy(), max(0.05, 1 - t / 1000)
        a = np.where(rng.random(n) < epsilon, rng.integers(2, size=n), surest(Q)(s))
        after, fell, _ = env.step(a == 1)
        i = np.arange(t * n, t * n + n) % diary            # when it is full, the oldest pages go
        S[i], A[i], N[i], F[i] = s, a, after, fell
        j = rng.integers(min(diary, t * n + n), size=128)  # 128 memories, at random
        with torch.no_grad(): later = old(seen(N[j])).max(1).values
        down = torch.as_tensor(F[j], dtype=torch.float32)
        target = torch.where(down == 1, -1.0, 0.99 * later)              # Bellman: -1 if it fell
        guess = Q(seen(S[j])).gather(1, torch.as_tensor(A[j])[:, None])[:, 0]
        loss = ((guess - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        for o, q in zip(old.parameters(), Q.parameters()): o.data.lerp_(q.data, slow)
        if t % 300 == 299: curve.append(seconds(surest(Q)))
    return Q, curve

for seed in (0, 1): print("DQN      ", *[f"{up:4.1f}" for up in dqn(seed=seed)[1]])
```
```text
DQN        4.0  3.9  4.1  3.0  2.1  2.6  3.1 10.0 10.0  3.9
DQN        3.3  9.8  2.5  2.4  4.2  5.7  6.1  8.4 10.0 10.0
```

It gets to 10 seconds, the maximum. But look at the first row: 10, 10, and then **3.9**. It learned and then unlearned, in less than a minute.

It is not a mistake in the code. When the broom is almost upright, the two moves are worth almost the same, and a small shift of the network is enough to swap them. With DQN this is what you always do: **evaluate often and save the best copy**, not the last one.

An honest note on the tricks. Repeating the experiment with six seeds shows this. Without the diary it does a little worse, as expected. Without the slow copy, here, it actually does **better**: 6.7 seconds on average against 4.7. The slow copy was born for much harder problems, such as video games. When you read "it is indispensable", always ask: indispensable where?

### Step 3: REINFORCE

Now the network gives probabilities, and the move is **drawn** from them. There is no need for $\varepsilon$ any more: as long as the network is uncertain, it explores by itself. `play` plays 200 decisions with 16 brooms and writes everything down; then the return is computed going backwards from the last move.

```python
def play(net, env, turns):
    """Draws every move from the network's probabilities, and writes everything down"""
    pages = []
    for _ in range(turns):
        s = seen(env.look())
        with torch.no_grad(): chances = torch.distributions.Categorical(logits=net(s))
        a = chances.sample()
        after, fell, done = env.step(a.numpy() == 1)
        page = s, a, chances.log_prob(a), seen(after), fell, done
        pages.append([torch.as_tensor(p) for p in page])
    return [torch.stack(column) for column in zip(*pages)]

def log_prob(net, S, A): return torch.distributions.Categorical(logits=net(S)).log_prob(A)

def reinforce(rounds=40, n=16, turns=200, seed=0):
    torch.manual_seed(seed)
    env, net, curve = Brooms(n, seed=seed), network(2), []
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for r in range(rounds):
        S, A, _, _, fell, done = play(net, env, turns)
        G, after = torch.zeros(turns, n), torch.zeros(n)
        for t in reversed(range(turns)):                   # the return, from the last move back
            after = torch.where(fell[t], -1.0, 0.99 * after * ~done[t])
            G[t] = after
        loss = -(log_prob(net, S, A) * G).mean()           # moves before a fall: less likely
        opt.zero_grad(); loss.backward(); opt.step()
        if r % 4 == 3: curve.append(seconds(surest(net)))
    return net, curve

for seed in (0, 1): print("REINFORCE", *[f"{up:4.1f}" for up in reinforce(seed=seed)[1]])
```
```text
REINFORCE  0.7  3.3  3.0  4.7  9.7  5.5  4.4  6.2 10.0 10.0
REINFORCE  0.2  3.3  3.1  9.9  9.7  5.5 10.0 10.0 10.0 10.0
```

Half the code, and the final result is more stable. But it took 128,000 decisions, that is, **43 minutes** of practice, more than five times DQN: each game is used only once.

### Step 4: PPO

Three blocks: play, compute the surprises with the critic, reread the same notes eight times with the brake. The number 0.95 next to 0.99 sets how far to add up the surprises.

```python
def ppo(rounds=10, n=16, turns=200, seed=0, clip=0.2, epochs=8, bonus=None):
    torch.manual_seed(seed)
    env, actor, critic, curve = Brooms(n, seed=seed), network(2), network(1), []
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], 1e-3)
    for r in range(rounds):
        S, A, before, N, fell, done = play(actor, env, turns)
        reward = -fell.float() + (bonus(N) if bonus else 0)
        with torch.no_grad(): V, V_next = critic(S)[..., 0], critic(N)[..., 0]
        surprise = reward + 0.99 * V_next * ~fell - V      # better or worse than expected?
        better, later = torch.zeros(turns, n), torch.zeros(n)
        for t in reversed(range(turns)):                   # add up the surprises that follow
            later = surprise[t] + 0.99 * 0.95 * later * ~done[t]
            better[t] = later
        goal = (better + V).flatten()
        S, A, before = S.flatten(0, 1), A.flatten(), before.flatten()
        better = ((better - better.mean()) / (better.std() + 1e-6)).flatten()
        for _ in range(epochs):                            # the same pages, read eight times
            for j in torch.randperm(turns * n).split(400):
                ratio = (log_prob(actor, S[j], A[j]) - before[j]).exp()
                gain = torch.min(ratio * better[j], ratio.clamp(1 - clip, 1 + clip) * better[j])
                loss = -gain.mean() + ((critic(S[j])[:, 0] - goal[j]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        curve.append(seconds(surest(actor)))
    return actor, curve

for seed in (0, 1):
    actor, curve = ppo(seed=seed)
    print("PPO      ", *[f"{up:4.1f}" for up in curve])
```
```text
PPO        5.9  4.4  6.6  9.2  9.8 10.0 10.0 10.0 10.0 10.0
PPO        4.7  9.9  6.8  7.0  8.5 10.0 10.0 10.0 10.0 10.0
```

![Seconds in balance, against minutes of practice: three attempts for each method](figures/practice.en.svg)

*The horizontal scales differ: REINFORCE trains for much longer.*

Halfway through training, after about 6 minutes of practice, the broom stays up for 10 seconds, and **it keeps doing so**. Look at the three lines of each chart: with PPO they agree, with DQN each tells its own story. In reinforcement learning this reliability counts as much as the result.

### Step 5: the real world arrives late

In the simulator the agent sees the broom in real time. A real camera takes a few hundredths of a second to send the image. Let us try the PPO agent with growing delays, without retraining it, next to a rule written by hand: `one_line` weighs the four numbers, adds them up and looks at the sign.

```python
delays = range(8)
print("the camera is late by, ms ", *[f"{20 * d:4d}" for d in delays])
def one_line(s): return s @ [0.05, 0.1, 1.0, 0.3] > 0      # written by hand, no training
for name, policy in (("PPO", surest(actor)), ("one line, by hand", one_line)):
    print(f"{name:26s}", *[f"{seconds(policy, d):4.1f}" for d in delays])
```
```text
the camera is late by, ms     0   20   40   60   80  100  120  140
PPO                        10.0 10.0 10.0 10.0  1.2  0.4  0.2  0.2
one line, by hand          10.0 10.0 10.0 10.0 10.0  1.5  0.2  0.2
```

![The same agent, with a camera that arrives late](figures/late.en.svg)

*Each bar is the average of 100 games.*

Up to 60 thousandths of a second it is perfect. At 80 it collapses. **No gradual decline to warn you**: it works, it works, it works, it falls. It is the so-called *sim-to-real gap*, the distance between the simulator and reality.

And then there is the second row. A one-line formula, with no training, holds up as well as PPO and even tolerates one more delay. For a broom on a cart the solution has been known for decades. We used reinforcement learning to learn it, not because it was needed.

### Step 6: teaching what people like

When is it really needed? When **nobody can write** the formula. A person looks at the broom and thinks: "I like it better this way". They cannot tell you why, but put in front of two clips they can choose.

So here is what we do:

1. we show 300 pairs of half-second clips and ask each time which one they prefer;
2. we train a **judge** (*reward model*), a network that gives a mark to each situation;
3. we use that mark as the reward for PPO.

The judge learns with a simple idea: if the person preferred clip 1, its mark must be higher.

$$
P(1 \text{ preferred to } 2) = \frac{1}{1 + e^{-(v_1 - v_2)}}
$$

It is the sigmoid of logistic regression applied to the **difference** between the two marks $v_1$ and $v_2$. With equal marks the probability is 50%, with a 2-point lead it is 88%. The formula bears the names of Bradley and Terry.

In the simulation the person prefers the broom one metre to the right of the centre, perhaps because they are sitting there. `taste` holds this secret, and the judge never sees it: it sees only the choices.

```python
def place(policy, n=100):
    """Where the cart is, on average, in metres from the centre (positive: to the right)"""
    env, x = Brooms(n, seed=99), []
    for _ in range(500): x.append(env.step(policy(env.look()))[0][:, 0])
    return np.mean(x[100:])

torch.manual_seed(0)
stage = Brooms(200, seed=5)
stage.s[:, 0] = np.linspace(-2, 2, 200)                   # clips from every part of the track
clips = play(actor, stage, 25)[3].transpose(0, 1)          # 200 clips, half a second each
one, two = torch.randint(200, (2, 300))                    # 300 times: "which one do you prefer?"
def taste(c): return -3 * (c[..., 0] / 0.4 - 1).abs().mean(1)            # hidden from the judge
prefers_one = (torch.rand(300) < torch.sigmoid(taste(clips[one]) - taste(clips[two]))).float()

judge = network(1)
opt = torch.optim.Adam(judge.parameters(), 1e-3, weight_decay=1e-3)
for _ in range(200):
    gap = judge(clips[one]).mean((1, 2)) - judge(clips[two]).mean((1, 2))
    loss = nn.functional.binary_cross_entropy_with_logits(gap, prefers_one)
    opt.zero_grad(); loss.backward(); opt.step()
agree = ((gap > 0) == (prefers_one == 1)).float().mean()
print(f"the judge agrees with the person {agree:.0%} of the time")

def harsh(N):                                              # almost always below zero
    with torch.no_grad(): return 0.02 * judge(N)[..., 0]
def kind(N): return 0.02 * torch.sigmoid(harsh(N) / 0.02)  # the same tastes, from 0 to 0.02

agents = {"do not fall": actor, "+ harsh judge": ppo(12, bonus=harsh)[0],
          "+ kind judge": ppo(48, bonus=kind)[0]}
for name, net in agents.items():
    print(f"{name:14s} up {seconds(surest(net)):4.1f} seconds, at {place(surest(net)):+.2f} m")
```
```text
the judge agrees with the person 87% of the time
do not fall    up 10.0 seconds, at -0.06 m
+ harsh judge  up  0.9 seconds, at -0.01 m
+ kind judge   up 10.0 seconds, at +0.85 m
```

![From 300 comparisons to a mark for every position](figures/judge.en.svg)

*The best mark has been set to zero in both curves, so that they can be compared.*

The judge has rebuilt the person's taste: the maximum is right around 1 metre. It has not copied it perfectly, but the order is right.

Now the three final lines.

- **Only "do not fall"**: it stays near the centre.
- **With the harsh judge**: it lasts **0.9 seconds**. Its marks are almost always negative, so every moment standing costs something. Falling costs 1 point, once. The agent did the sums, and falling at once pays off.
- **With the kind judge**: same tastes, but marks turned into numbers between 0 and 0.02. It stays up 10 seconds and goes to stand 0.85 metres from the centre, almost where the person wanted.

Between the second case and the third the taste has not changed, only the scale of the numbers. It is the same reward hacking as the robot going back and forth. With other seeds the final position changes a little, usually between 0.4 and 0.9 metres.

Run it: `python learn.py run 36`.

## In production

### From the broom to language models

Step 6, on a large scale, is called **RLHF** (*reinforcement learning from human feedback*), and is one of the ways a model that can only continue a text becomes an assistant.

| The broom | A language model |
|---|---|
| State: four numbers | The text written so far |
| Action: right or left | The next token, out of tens of thousands |
| Game: up to 10 seconds | A whole answer |
| 300 pairs of clips | Many thousands of pairs of answers |
| Judge: "one metre to the right" | Judge: "clear, correct, kind" |
| Trick: falling at once | Trick: long, self-assured, flattering answers |

There is one important difference. The LLM starts out **already good**, and the risk is ruining it by chasing the judge's marks. That is why a penalty is added when it moves too far from the starting model: it is the same idea as PPO's brake.

Two relatives you will often meet:

- **DPO** skips the judge and the playing, and learns directly from the pairs. It is the one mentioned in the lesson on LoRA.
- **GRPO** does without the critic: it generates a group of answers to the same question and rewards those better than the group's average. It is widely used when the mark can be computed, for example "is the result of the problem right?".

### The libraries

Nobody rewrites PPO in production. The environment is described with **Gymnasium**, the de facto standard, and the algorithm is taken from **Stable-Baselines3**:

```python
# pip install gymnasium stable-baselines3
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

env = make_vec_env("CartPole-v1", n_envs=16, seed=0)      # our broom, already made
model = PPO("MlpPolicy", env, verbose=1, seed=0)
model.learn(total_timesteps=100_000)

mean, spread = evaluate_policy(model, gym.make("CartPole-v1"), n_eval_episodes=100)
print(mean, spread)                                       # 500 is the maximum: ten seconds
model.save("broom")
```

For a problem of your own you write a class with two methods: `reset`, which starts a game, and `step`, which receives the action and returns state, reward and end. Like `Brooms`.

### Which algorithm

| Situation | Where to start |
|---|---|
| You do not know, and have a fast simulator | PPO |
| Few actions, slow simulator | DQN, which reuses the data |
| Continuous actions: angles, forces, amounts | SAC, which reuses the data and keeps exploration alive |
| You only have data already recorded, no simulator | Offline reinforcement learning, with great care |
| Known rules and planning: chess, routes | Tree search, as in AlphaZero, or optimisation |
| You know the physics and the sums are simple | Control theory |

### From the simulator to the world

Step 5 shows the most common problem. The remedies that work:

- **measure the world first**: delays, friction, sensor noise. The delay could have been measured in an afternoon;
- **vary the simulator**: every game with a different weight, length and friction, so that the agent does not get used to a single world. It is called *domain randomization*;
- **add to the state what is missing**: with a delay, the latest moves made are needed too;
- **install a guardian**: a simple rule that takes over if the situation goes beyond the limits.

### Before choosing reinforcement learning

Three questions. If one answer is no, look for another road.

1. Can I make hundreds of thousands of attempts without hurting anybody?
2. Can I write a reward that, taken literally, gives what I want?
3. Have I already tried a simple rule, and is it not enough?

## Where it breaks

**You keep the last model instead of the best.** With DQN the last may be worth 3.9 seconds when the best was worth 10. Evaluate at fixed intervals and save the best copy.

**You compare two algorithms with a single seed.** The three red lines in the chart come from the same code. With one seed you can prove whatever you like. Use at least five.

**The rewards have the wrong scale.** Marks that are always negative teach it to finish quickly, marks that are always positive never to finish. Write down what the laziest strategy earns, and compare it with the one you want.

**You confuse "it fell" with "time is up".** If the game stops at the tenth second, the broom was still standing. Marking it as a fall teaches something false. In the code `fell` and `done` are separate on purpose.

**You trust the judge's score.** The judge is a model, and the agent looks for its mistakes. If the mark goes up but people are less happy, it is the judge that has been fooled.

**You forget to put the numbers on the same scale.** The lean gets to 0.2, the position to 2.4. Without `SCALE` the network sees almost only the position, which is the least urgent.

## Key terms

| Term | What it means |
|---|---|
| Deep reinforcement learning | Reinforcement learning with a network in place of the table |
| DQN | A network that estimates how much each action is worth |
| Replay buffer | The diary of experiences, studied at random |
| Target network | The slow copy of the network, used to compute the target |
| Policy gradient | Making the moves that went well more likely |
| REINFORCE | The simplest policy gradient, with the return as the weight |
| Actor and critic | One network chooses the move, the other judges the situation |
| Advantage | How much better than expected a move went |
| PPO | Rereads the same data several times, with a limit on changes |
| Sim-to-real gap | The difference between the simulator and reality |
| Domain randomization | Constantly changing the simulator during training |
| Reward model | A model that gives marks, learned from people's comparisons |
| RLHF | Refining a model with people's preferences |

## Exercise: The pieces of PPO and of a judge

Modern algorithms are made of a few short formulas that are easy to get wrong. Write them one at a time. NumPy is enough.

- **`ReplayBuffer`** is the diary: when it is full, it overwrites the oldest pages. *Hint: the position of the next row is the number of rows written modulo the capacity.*
- **`advantages`** adds up the future surprises, more and more discounted. *Hint: go backwards. A fall sets the value of the next state to zero, the end of a game sets the sum to zero.*
- **`ppo_gain`** applies the brake. *Hint: with a negative advantage the minimum works the other way round, but the formula does not change.*
- **`preference_loss`** trains the judge from comparisons. *Hint: `np.logaddexp(0, -x)` computes $\ln(1 + e^{-x})$ without overflow.*

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 36
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

1. **By hand.** The critic gave −0.3 before the move and −0.8 after, with no fall. What is the surprise worth? Should the move be encouraged? And if the probability of the move goes from 0.5 to 0.65, what is $\rho$ worth? *Hint: $0 + 0.99 \times (-0.8) + 0.3$.*
2. **Save the best copy.** Change `dqn` so that it returns the network with the highest mark. How much does the result change over five seeds? *Hint: `copy.deepcopy(Q.state_dict())` when the mark improves. Then evaluate with a seed other than 99, so as not to reward luck.*
3. **Remembering the moves.** With a 100 ms delay the agent does not know what it has just done. Add the last 5 pushes to the state and retrain PPO with the delay. *Hint: `network` goes from 4 to 9 inputs; it is best to keep the moves inside `Brooms`, and return them with `look`.*
4. **Fewer comparisons.** Try step 6 again with 30 comparisons and then with 1,000. When does the judge stop being useful? *Hint: draw the mark for every position before starting PPO, it takes a second.*

**Done when** you have an environment of your own with `reset` and `step`, even a small one, a PPO agent that beats a hand-written rule over five seeds, a test with the simulator modified, and two lines explaining whether reinforcement learning was really needed.

## Check your understanding

**1. Why is the Q-learning table not enough for the broom?**

- **A.** There are too many actions
- **B.** The states are endless: you will hardly ever be in exactly the same one twice
- **C.** The table cannot hold negative numbers

<details>
<summary>Answer</summary>

**B.** You need something that can draw a sensible answer for a state never seen, by looking at similar ones: a network.

</details>

**2. In DQN, what is the diary of past experiences (replay buffer) for?**

- **A.** To make training faster by skipping the network
- **B.** To save the best model
- **C.** To mix different experiences, instead of studying only the last moments, all alike

<details>
<summary>Answer</summary>

**C.** Neighbouring moments are alike. Studying only those makes you forget everything else.

</details>

**3. A move takes you from an expected value of −0.5 to one of −0.2, without a fall. What does the actor do?**

- **A.** It raises the probability of that move in similar situations
- **B.** It lowers it, because the value is still negative
- **C.** Nothing, until the game is over

<details>
<summary>Answer</summary>

**A.** What counts is the comparison with what was expected. The situation improved by about 0.3.

</details>

**4. What does PPO limit with its clip?**

- **A.** The length of the games
- **B.** The maximum value of the rewards
- **C.** How much the policy can gain by moving away from the one that collected the data

<details>
<summary>Answer</summary>

**C.** The data describe how the old policy played. If the new one is too different, they no longer hold.

</details>

**5. With the harsh judge, which almost always gives negative marks, the agent lets the broom fall in less than a second. Why?**

- **A.** Every moment standing costs something, so ending at once pays off
- **B.** The judge has not understood the person's tastes
- **C.** The training was too short to learn balance

<details>
<summary>Answer</summary>

**A.** Falling costs 1 point, once. Staying up cost more.

</details>

## Go deeper

- [Gymnasium: Cart Pole](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [OpenAI Spinning Up: Proximal Policy Optimization](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)

---

[← 35. Reinforcement learning: learning by trying](../35-rl-basics/README.md) &nbsp;·&nbsp; [37. Training pipelines: from a notebook to a reliable process →](../../08-from-model-to-production/37-ml-pipelines/README.md)
