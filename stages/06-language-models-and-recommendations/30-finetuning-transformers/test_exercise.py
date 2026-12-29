from helpers import load

ex = load(__file__)

import numpy as np

VOCAB = {p: i for i, p in enumerate("[PAD] [UNK] [CLS] [SEP] [MASK] un believ ##believ ##able ##a the refund "
                                    "##ed deliver ##y".split())}


def names(text, longest=64):
    back = {i: p for p, i in VOCAB.items()}
    return [back[i] for i in ex.tokenize(text, VOCAB, longest)]


def test_pieces():
    assert names("The unbelievable refund") == ["[CLS]", "the", "un", "##believ", "##able", "refund", "[SEP]"]
    assert names("delivery refunded") == ["[CLS]", "deliver", "##y", "refund", "##ed", "[SEP]"]


def test_unknown_words_leave_no_pieces():
    assert names("unx refundedz the") == ["[CLS]", "[UNK]", "[UNK]", "the", "[SEP]"]
    assert names("") == ["[CLS]", "[SEP]"]


def test_cutting_keeps_the_end():
    assert names("the the the the", 4) == ["[CLS]", "the", "the", "[SEP]"]
    assert names("the the", 4) == ["[CLS]", "the", "the", "[SEP]"]


def test_pad():
    ids, mask = ex.pad([[2, 7, 3], [2, 3]])
    assert ids.tolist() == [[2, 7, 3], [2, 3, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0]]


def test_hide_follows_the_80_10_10_rule():
    rng = np.random.default_rng(0)
    ids = rng.integers(5, 1000, (400, 500))
    before, can = ids.copy(), np.ones(ids.shape, bool)
    can[:, 0] = False
    new, target = ex.hide(ids, can, 4, 1000, np.random.default_rng(1))
    chosen = target != -100
    assert (ids == before).all()
    assert not chosen[:, 0].any() and abs(chosen[:, 1:].mean() - .15) < .01
    assert (target[chosen] == ids[chosen]).all() and (new[~chosen] == ids[~chosen]).all()
    assert abs((new[chosen] == 4).mean() - .8) < .01
    assert abs((new[chosen] == ids[chosen]).mean() - .1) < .01


def test_mean_ignores_the_padding():
    v = np.array([[[1., 2.], [3., 4.], [100., 100.]], [[5., 6.], [100., 100.], [100., 100.]]])
    got = ex.mean_vector(v, np.array([[1, 1, 0], [1, 0, 0]]))
    assert np.allclose(got, [[2, 3], [5, 6]])
