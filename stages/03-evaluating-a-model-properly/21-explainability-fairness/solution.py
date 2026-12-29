"""A reason for every decision: reference solution"""
import numpy as np


def sampled_shapley(model, person, background, orders, rng):
    """Shapley values estimated on a few random orders. Return (start, values).

    model: function from a table (rows, features) to one prediction per row. person: 1-D array.
    background: table of typical rows. `start` is the average prediction on the background.
    For each of the `orders` random orders, begin with the background and copy the person's features
    into all its rows, one at a time: the change of the average prediction goes to that feature.
    Average over the orders. The model must be called at most once per step."""
    person, background = np.asarray(person, float), np.asarray(background, float)
    start, values = model(background).mean(), np.zeros(len(person))
    for _ in range(orders):
        rows, before = background.copy(), start
        for j in rng.permutation(len(person)):
            rows[:, j] = person[j]
            now = model(rows).mean()
            values[j] += now - before
            before = now
    return float(start), values / orders


def group_report(repaid, approved, group, smallest=30):
    """For each group a dict with:

    approved      share of approved                                   (demographic parity)
    good_approved share of approved among those who repay             (equal opportunity)
    approved_good share of those who repay among the approved         (predictive parity)

    A share computed on fewer than `smallest` people is None: too few to say anything."""
    repaid, approved = np.asarray(repaid, bool), np.asarray(approved, bool)
    group = np.asarray(group)
    share = lambda what, among: float(what[among].mean()) if among.sum() >= smallest else None
    return {g: {"approved": share(approved, group == g),
                "good_approved": share(approved, (group == g) & repaid),
                "approved_good": share(repaid, (group == g) & approved)}
            for g in np.unique(group).tolist()}


def smallest_change(model, person, moves, limit):
    """The cheapest change that takes the prediction to `limit` or above.

    `moves` is a list of (feature index, new value, cost). You may use one move or two on different
    features; the cost of two is their sum. Return the list of moves used, [] if the person is already
    above the limit, None if nothing is enough. With equal cost, a single move wins."""
    person = np.asarray(person, float)
    options = [[]] + [[m] for m in moves]
    options += [[a, b] for i, a in enumerate(moves) for b in moves[i + 1:] if a[0] != b[0]]
    for option in sorted(options, key=lambda o: (sum(m[2] for m in o), len(o))):
        new = person.copy()
        for j, value, _ in option:
            new[j] = value
        if model(new[None])[0] >= limit:
            return option
    return None
