from helpers import load

ex = load(__file__)

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("micro", [1, 3, 4, 10, 99])
def test_same_gradient_as_the_full_batch(micro):
    torch.manual_seed(0)
    model, x, y = nn.Linear(5, 2), torch.randn(10, 5), torch.randn(10, 2)
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    expected = [p.grad.clone() for p in model.parameters()]
    assert ex.accumulate(model, nn.functional.mse_loss, x, y, micro) == pytest.approx(loss.item(), abs=1e-5)
    for p, g in zip(model.parameters(), expected):
        assert torch.allclose(p.grad, g, atol=1e-6)


def test_shards_cover_everything():
    parts = [ex.shard(10, 4, r, epoch=0) for r in range(4)]
    assert [len(p) for p in parts] == [3] * 4
    assert set(sum(parts, [])) == set(range(10))
    parts = [ex.shard(12, 4, r, epoch=0) for r in range(4)]
    assert sorted(sum(parts, [])) == list(range(12))


def test_epochs_differ_but_are_reproducible():
    assert ex.shard(100, 2, 0, epoch=1) == ex.shard(100, 2, 0, epoch=1)
    assert ex.shard(100, 2, 0, epoch=1) != ex.shard(100, 2, 0, epoch=2)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_ring(n):
    table = [[10 ** w * (c + 1) for c in range(n)] for w in range(n)]
    before = [list(r) for r in table]
    out, sent = ex.ring_allreduce(table)
    assert out == [[sum(row[c] for row in before) for c in range(n)]] * n
    assert sent == 2 * (n - 1)
    assert table == before
