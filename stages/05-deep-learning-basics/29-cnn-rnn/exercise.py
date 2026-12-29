"""Causal convolutions and gates, by hand

Instructions in README.md. Check your work with: python learn.py check 29
"""
import numpy as np


def conv1d(x, w, stride=1, dilation=1):
    """x (channels, time), w (out channels, channels, kernel). Returns (out channels, positions). No padding, no bias."""
    raise NotImplementedError("your turn")


def causal(x, w, dilation=1):
    """Like conv1d with stride 1, but as long as x: position t sees only times up to t."""
    raise NotImplementedError("your turn")


def receptive_field(layers):
    """layers: [(kernel, stride, dilation)] from the first to the last. How many inputs one output sees."""
    raise NotImplementedError("your turn")


def params(channels_in, channels_out, kernel, time):
    """(convolutional, dense), both with bias. The dense layer goes from all the input numbers to channels_out * time numbers."""
    raise NotImplementedError("your turn")


def gru_step(x, h, W, U, b):
    """x (inputs,), h (size,). W, U, b: dicts with the keys "z", "r", "n".

    z = sigmoid(W x + U h + b)          how much to rewrite
    r = sigmoid(W x + U h + b)          how much of the old note to use
    n = tanh(W x + U (r * h) + b)       the new note
    returns (1 - z) * h + z * n
    """
    raise NotImplementedError("your turn")


def half_life(z):
    """Smallest whole number of steps after which at most half of the first note is left."""
    raise NotImplementedError("your turn")
