"""Decide, get it wrong, correct

Instructions in README.md. Check your work with: python learn.py check 37
"""
import math


def ucb_choice(totals, visits, day):
    """Index of the option with the highest total / visits + sqrt(ln(day) / (2 * visits)).
    An option never tried is chosen at once (the first one, if there are several)."""
    raise NotImplementedError("your turn")


def discounted_return(rewards, gamma):
    """r1 + gamma * r2 + gamma^2 * r3 + ..."""
    raise NotImplementedError("your turn")


def value_iteration(rules, gamma, rounds=500):
    """rules[state][action] is a list of (probability, reward, next_state); next_state is None
    when the game ends. Return two dicts: the value of each state and its best action."""
    raise NotImplementedError("your turn")


def q_update(Q, state, action, reward, new, end, alpha, gamma):
    """One step of Q-learning. Q[state][action] is a number: change it in place, moving it by
    `alpha` towards reward + gamma * best value of `new` (only the reward if `end` is true).
    Return the surprise: target minus the old value."""
    raise NotImplementedError("your turn")
