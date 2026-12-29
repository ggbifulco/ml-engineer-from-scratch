"""Preparing texts for a transformer

Instructions in README.md. Check your work with: python learn.py check 32
"""
import numpy as np


def tokenize(text, vocab, longest):
    """Turn a text into token ids: [CLS] pieces... [SEP], at most `longest` in all.

    Lower the case and split on spaces. Each word becomes the longest piece found in `vocab` (a dict
    piece -> id), then the next one with "##" in front, and so on. A word that cannot be completed is
    a single [UNK]. If the text is too long, cut the pieces, never [CLS] or [SEP]."""
    raise NotImplementedError("your turn")


def pad(batch, pad_id=0):
    """Bring lists of ids of different lengths to the longest. Return (ids, mask), two integer arrays
    of shape (texts, longest); the mask is 1 on the real tokens and 0 on the padding."""
    raise NotImplementedError("your turn")


def hide(ids, can_hide, mask_id, words, rng, share=.15):
    """BERT's rule for pretraining. Return (new ids, targets) without changing `ids`.

    Each position where can_hide is True is chosen with probability `share`. Of the chosen ones, 80%
    become mask_id, 10% a random id from 0 to words - 1, 10% stay as they are. The targets hold the
    original id on the chosen positions and -100 elsewhere."""
    raise NotImplementedError("your turn")


def mean_vector(vectors, mask):
    """One vector per text: the average of its tokens' vectors, padding excluded.
    vectors: (texts, longest, size). mask: (texts, longest). Result: (texts, size)."""
    raise NotImplementedError("your turn")
