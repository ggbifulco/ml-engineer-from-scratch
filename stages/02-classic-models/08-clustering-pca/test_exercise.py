from helpers import load

ex = load(__file__)

import numpy as np
import pytest

rng = np.random.default_rng(0)
CENTRES = np.array([[0, 0], [100, 0], [0, 100], [100, 100]])
BLOBS = np.concatenate([c + rng.normal(size=(50, 2)) for c in CENTRES])


def test_kmeans_pp_covers_distant_groups():
    hits = 0
    for seed in range(50):
        c = ex.kmeans_pp(BLOBS, 4, np.random.default_rng(seed))
        assert c.shape == (4, 2)
        hits += len({tuple((p > 50).tolist()) for p in c}) == 4
    assert hits >= 48  # uniform choices would manage about 5


def test_duplicated_points_do_not_crash():
    assert ex.kmeans_pp(np.ones((5, 2)), 3, np.random.default_rng(0)).shape == (3, 2)


L = rng.normal(size=(300, 1)) @ [[3.0, 4.0, 0.0]] + rng.normal(0, 0.1, (300, 3)) + [10, 20, 30]


def test_pca_finds_the_line():
    p = ex.PCA(1).fit(L)
    assert np.allclose(p.directions[0], [0.6, 0.8, 0], atol=0.02)
    assert p.ratio[0] > 0.99


def test_new_data_uses_the_training_mean():
    p = ex.PCA(2).fit(L)
    assert np.allclose(p.transform(p.mean[None]), 0)
    assert np.allclose(p.transform(L[:1]), p.transform(L)[:1])


def test_reconstruction_error_flags_the_odd_one_out():
    p = ex.PCA(1).fit(L)
    odd = p.mean + [0, 0, 5]
    assert p.reconstruction_error(odd[None])[0] == pytest.approx(25, rel=0.05)
    assert p.reconstruction_error(L).mean() < 0.05
