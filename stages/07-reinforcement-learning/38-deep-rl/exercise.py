"""The pieces of PPO and of a judge

Instructions in README.md. Check your work with: python learn.py check 38
"""
import numpy as np


class ReplayBuffer:
    """A diary with room for `capacity` experiences. When it is full, the oldest ones go."""

    def __init__(self, capacity, seed=0):
        self.capacity, self.rng = capacity, np.random.default_rng(seed)
        self.rows, self.written = [], 0

    def add(self, row):
        raise NotImplementedError("your turn")

    def sample(self, n):
        """n rows at random, all different (all the rows, if there are fewer than n)."""
        raise NotImplementedError("your turn")


def advantages(reward, V, V_next, fell, done, gamma=0.99, lam=0.95):
    """One game after another, step by step. surprise = reward + gamma * V_next - V, where V_next
    counts 0 if it fell. advantage[t] = surprise[t] + gamma * lam * advantage[t + 1], and the sum
    restarts after a step with done[t]. (done without fell means that time ran out.)"""
    raise NotImplementedError("your turn")


def ppo_gain(new_logp, old_logp, advantage, clip=0.2):
    """The mean of min(ratio * A, clipped ratio * A), where ratio = new / old probability.
    The arguments are arrays; the first two hold logarithms of probabilities."""
    raise NotImplementedError("your turn")


def preference_loss(winner_marks, loser_marks):
    """The mean of -ln(sigmoid(mark of the winner - mark of the loser)), stable for any mark."""
    raise NotImplementedError("your turn")
