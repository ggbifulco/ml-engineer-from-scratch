"""Reinforcement learning with neural networks

A broom balanced on a cart, and a neural network that learns not to let it fall. Build DQN, policy gradient and PPO, then teach the agent a person's tastes from 300 comparisons: the same idea used to refine LLMs.
https://futureintelligence.space/academy/paths/ml-engineer/deep-rl
"""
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

delays = range(8)
print("the camera is late by, ms ", *[f"{20 * d:4d}" for d in delays])
def one_line(s): return s @ [0.05, 0.1, 1.0, 0.3] > 0      # written by hand, no training
for name, policy in (("PPO", surest(actor)), ("one line, by hand", one_line)):
    print(f"{name:26s}", *[f"{seconds(policy, d):4.1f}" for d in delays])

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
