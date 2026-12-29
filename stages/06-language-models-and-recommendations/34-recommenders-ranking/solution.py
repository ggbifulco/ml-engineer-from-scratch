"""From scores to a good list: reference solution"""
import numpy as np


def recommend(person, films, bias, seen, k):
    """Indices of the k films with the highest score person @ film + bias, best first.
    Leave out the ones in `seen` (a list of indices). Return fewer than k if there are not enough."""
    scores = np.asarray(films, float) @ np.asarray(person, float) + np.asarray(bias, float)
    scores[list(seen)] = -np.inf
    order = np.argsort(-scores, kind="stable")[:k]
    return [int(i) for i in order if scores[i] > -np.inf]


def ndcg(recommended, gains, k):
    """NDCG at k. `gains` maps a film to its value (stars, minutes...): films not in it are worth 0.
    The ideal list holds the best k gains, recommended or not. Return 0.0 if every gain is 0."""
    dcg = lambda values: sum(v / np.log2(i + 2) for i, v in enumerate(values))
    best = dcg(sorted(gains.values(), reverse=True)[:k])
    return float(dcg([gains.get(f, 0) for f in recommended[:k]]) / best) if best else 0.0


def true_interest(log, looked_at):
    """Estimate how much each film interests people, without the effect of the position.

    `log` is a list of (film, position, clicked), one row each time a film was shown, positions from 0.
    `looked_at[position]` is the probability that the position is looked at. Weigh each click
    1 / looked_at[position] and divide by the times the film was shown. Return a dict."""
    shown, clicks = {}, {}
    for film, position, clicked in log:
        shown[film] = shown.get(film, 0) + 1
        clicks[film] = clicks.get(film, 0) + clicked / looked_at[position]
    return {f: clicks[f] / shown[f] for f in shown}


def with_variety(ranked, genre, k, most):
    """Go through `ranked` in order and pick k films with at most `most` of the same genre.
    If they are not enough, fill the empty places with the skipped ones, in order."""
    chosen, skipped, count = [], [], {}
    for film in ranked:
        if len(chosen) == k:
            break
        if count.get(genre[film], 0) < most:
            count[genre[film]] = count.get(genre[film], 0) + 1
            chosen.append(film)
        else:
            skipped.append(film)
    return chosen + skipped[:k - len(chosen)]
