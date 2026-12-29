from helpers import load

ex = load(__file__)

import numpy as np
import torch
import torch.nn.functional as F

rng = np.random.default_rng(0)


def test_conv1d_matches_pytorch():
    x, w = rng.normal(size=(3, 40)), rng.normal(size=(5, 3, 4))
    for stride, dilation in ((1, 1), (2, 1), (1, 3), (3, 2)):
        good = F.conv1d(torch.tensor(x)[None], torch.tensor(w), stride=stride, dilation=dilation)[0].numpy()
        assert np.allclose(ex.conv1d(x, w, stride, dilation), good)


def test_causal_never_looks_ahead():
    x, w = rng.normal(size=(2, 30)), rng.normal(size=(4, 2, 3))
    a = ex.causal(x, w, dilation=4)
    assert a.shape == (4, 30)
    y = x.copy()
    y[:, 20:] = 99
    b = ex.causal(y, w, dilation=4)
    assert np.allclose(a[:, :20], b[:, :20]) and not np.allclose(a[:, 20:], b[:, 20:])


def test_receptive_field():
    assert ex.receptive_field([(3, 1, 1)] * 2) == 5
    assert ex.receptive_field([(2, 1, 2**i) for i in range(4)]) == 16
    assert ex.receptive_field([(3, 1, 1), (2, 2, 1)] * 5) == 94


def test_params():
    assert ex.params(1, 16, 3, 100) == (64, 161_600)
    layer = torch.nn.Conv1d(6, 8, 5)
    assert ex.params(6, 8, 5, 10)[0] == sum(p.numel() for p in layer.parameters())


def test_gru_step():
    W, U = ({g: rng.normal(size=(4, n)) for g in "zrn"} for n in (3, 4))
    b, x, h = {g: np.zeros(4) for g in "zrn"}, rng.normal(size=3), rng.normal(size=4)
    shut = ex.gru_step(x, h, W, U, {**b, "z": np.full(4, -50.0)})
    assert np.allclose(shut, h)  # gate shut: the note does not change
    wide = ex.gru_step(x, h, W, U, {**b, "z": np.full(4, 50.0), "r": np.full(4, -50.0)})
    assert np.allclose(wide, np.tanh(W["n"] @ x))  # everything rewritten, the past ignored
    mixed = ex.gru_step(x, h, W, U, b)
    s = lambda a: 1 / (1 + np.exp(-a))
    z, r = s(W["z"] @ x + U["z"] @ h), s(W["r"] @ x + U["r"] @ h)
    assert np.allclose(mixed, (1 - z) * h + z * np.tanh(W["n"] @ x + U["n"] @ (r * h)))


def test_half_life():
    assert ex.half_life(0.5) == 1
    assert ex.half_life(0.27) == 3
    assert ex.half_life(0.05) == 14
