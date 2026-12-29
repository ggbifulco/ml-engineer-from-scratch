"""Decide, get it wrong, correct: reference solution"""
import math


def ucb_choice(totals, visits, day):
    """Index of the option with the highest total / visits + sqrt(ln(day) / (2 * visits)).
    An option never tried is chosen at once (the first one, if there are several)."""
    if 0 in visits:
        return visits.index(0)
    score = [t / n + math.sqrt(math.log(day) / (2 * n)) for t, n in zip(totals, visits)]
    return score.index(max(score))


def discounted_return(rewards, gamma):
    """r1 + gamma * r2 + gamma^2 * r3 + ..."""
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
    return G


def value_iteration(rules, gamma, rounds=500):
    """rules[state][action] is a list of (probability, reward, next_state); next_state is None
    when the game ends. Return two dicts: the value of each state and its best action."""
    def worth(V, outcomes):
        return sum(p * (r + (gamma * V[s] if s is not None else 0)) for p, r, s in outcomes)

    V = dict.fromkeys(rules, 0.0)
    for _ in range(rounds):
        V = {s: max(worth(V, o) for o in actions.values()) for s, actions in rules.items()}
    return V, {s: max(a, key=lambda x: worth(V, a[x])) for s, a in rules.items()}


def q_update(Q, state, action, reward, new, end, alpha, gamma):
    """One step of Q-learning. Q[state][action] is a number: change it in place, moving it by
    `alpha` towards reward + gamma * best value of `new` (only the reward if `end` is true).
    Return the surprise: target minus the old value."""
    target = reward + (0 if end else gamma * max(Q[new].values()))
    surprise = target - Q[state][action]
    Q[state][action] += alpha * surprise
    return surprise
