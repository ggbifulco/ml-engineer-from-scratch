"""Causal convolutions and gates, by hand: reference solution"""
import numpy as np


def conv1d(x, w, stride=1, dilation=1):
    """x (channels, time), w (out channels, channels, kernel). Returns (out channels, positions). No padding, no bias."""
    k = w.shape[2]
    reach = (k - 1) * dilation
    starts = range(0, x.shape[1] - reach, stride)
    return np.stack([np.einsum("ock,ck->o", w, x[:, i : i + reach + 1 : dilation]) for i in starts], 1)


def causal(x, w, dilation=1):
    """Like conv1d with stride 1, but as long as x: position t sees only times up to t."""
    zeros = np.zeros((x.shape[0], (w.shape[2] - 1) * dilation))
    return conv1d(np.hstack([zeros, x]), w, dilation=dilation)


def receptive_field(layers):
    """layers: [(kernel, stride, dilation)] from the first to the last. How many inputs one output sees."""
    size, jump = 1, 1
    for k, s, d in layers:
        size += (k - 1) * d * jump
        jump *= s
    return size


def params(channels_in, channels_out, kernel, time):
    """(convolutional, dense), both with bias. The dense layer goes from all the input numbers to channels_out * time numbers."""
    return channels_out * (channels_in * kernel + 1), (channels_in * time + 1) * channels_out * time


def gru_step(x, h, W, U, b):
    """x (inputs,), h (size,). W, U, b: dicts with the keys "z", "r", "n".

    z = sigmoid(W x + U h + b)          how much to rewrite
    r = sigmoid(W x + U h + b)          how much of the old note to use
    n = tanh(W x + U (r * h) + b)       the new note
    returns (1 - z) * h + z * n
    """
    sigmoid = lambda a: 1 / (1 + np.exp(-a))
    z, r = (sigmoid(W[g] @ x + U[g] @ h + b[g]) for g in "zr")
    n = np.tanh(W["n"] @ x + U["n"] @ (r * h) + b["n"])
    return (1 - z) * h + z * n


def half_life(z):
    """Smallest whole number of steps after which at most half of the first note is left."""
    steps, left = 0, 1.0
    while left > 0.5:
        left *= 1 - z
        steps += 1
    return steps
