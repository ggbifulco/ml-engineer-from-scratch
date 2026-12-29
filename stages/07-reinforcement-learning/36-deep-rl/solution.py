"""The pieces of PPO and of a judge: reference solution"""
import numpy as np


class ReplayBuffer:
    """A diary with room for `capacity` experiences. When it is full, the oldest ones go."""

    def __init__(self, capacity, seed=0):
        self.capacity, self.rng = capacity, np.random.default_rng(seed)
        self.rows, self.written = [], 0

    def add(self, row):
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            self.rows[self.written % self.capacity] = row
        self.written += 1

    def sample(self, n):
        """n rows at random, all different (all the rows, if there are fewer than n)."""
        picked = self.rng.choice(len(self.rows), min(n, len(self.rows)), replace=False)
        return [self.rows[i] for i in picked]


def advantages(reward, V, V_next, fell, done, gamma=0.99, lam=0.95):
    """One game after another, step by step. surprise = reward + gamma * V_next - V, where V_next
    counts 0 if it fell. advantage[t] = surprise[t] + gamma * lam * advantage[t + 1], and the sum
    restarts after a step with done[t]. (done without fell means that time ran out.)"""
    out, later = np.zeros(len(reward)), 0.0
    for t in reversed(range(len(reward))):
        surprise = reward[t] + gamma * V_next[t] * (not fell[t]) - V[t]
        later = surprise + gamma * lam * later * (not done[t])
        out[t] = later
    return out


def ppo_gain(new_logp, old_logp, advantage, clip=0.2):
    """The mean of min(ratio * A, clipped ratio * A), where ratio = new / old probability.
    The arguments are arrays; the first two hold logarithms of probabilities."""
    ratio, A = np.exp(np.asarray(new_logp) - np.asarray(old_logp)), np.asarray(advantage)
    return float(np.minimum(ratio * A, np.clip(ratio, 1 - clip, 1 + clip) * A).mean())


def preference_loss(winner_marks, loser_marks):
    """The mean of -ln(sigmoid(mark of the winner - mark of the loser)), stable for any mark."""
    gap = np.asarray(winner_marks, float) - np.asarray(loser_marks, float)
    return float(np.logaddexp(0, -gap).mean())
