"""Preparing texts for a transformer: reference solution"""
import numpy as np


def tokenize(text, vocab, longest):
    """Turn a text into token ids: [CLS] pieces... [SEP], at most `longest` in all.

    Lower the case and split on spaces. Each word becomes the longest piece found in `vocab` (a dict
    piece -> id), then the next one with "##" in front, and so on. A word that cannot be completed is
    a single [UNK]. If the text is too long, cut the pieces, never [CLS] or [SEP]."""
    ids = []
    for word in text.lower().split():
        out, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = ("##" if start else "") + word[start:end]
                if piece in vocab:
                    out.append(vocab[piece])
                    start = end
                    break
            else:
                out = [vocab["[UNK]"]]
                break
        ids += out
    return [vocab["[CLS]"]] + ids[:longest - 2] + [vocab["[SEP]"]]


def pad(batch, pad_id=0):
    """Bring lists of ids of different lengths to the longest. Return (ids, mask), two integer arrays
    of shape (texts, longest); the mask is 1 on the real tokens and 0 on the padding."""
    longest = max(map(len, batch))
    ids = np.array([list(b) + [pad_id] * (longest - len(b)) for b in batch])
    mask = np.array([[1] * len(b) + [0] * (longest - len(b)) for b in batch])
    return ids, mask


def hide(ids, can_hide, mask_id, words, rng, share=.15):
    """BERT's rule for pretraining. Return (new ids, targets) without changing `ids`.

    Each position where can_hide is True is chosen with probability `share`. Of the chosen ones, 80%
    become mask_id, 10% a random id from 0 to words - 1, 10% stay as they are. The targets hold the
    original id on the chosen positions and -100 elsewhere."""
    chosen = (rng.random(ids.shape) < share) & can_hide
    dice = rng.random(ids.shape)
    new = np.where(chosen & (dice < .8), mask_id, ids)
    new = np.where(chosen & (dice >= .8) & (dice < .9), rng.integers(0, words, ids.shape), new)
    return new, np.where(chosen, ids, -100)


def mean_vector(vectors, mask):
    """One vector per text: the average of its tokens' vectors, padding excluded.
    vectors: (texts, longest, size). mask: (texts, longest). Result: (texts, size)."""
    m = mask[..., None]
    return (vectors * m).sum(1) / np.maximum(m.sum(1), 1)
