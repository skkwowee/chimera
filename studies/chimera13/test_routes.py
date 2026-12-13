import numpy as np
import torch
from geometry import distances
from run import replace
from scipy.spatial import cKDTree


def test_graph_detour_and_fallback():
    tree = cKDTree([[0, 0, 0], [100, 0, 0], [150, 0, 0]])
    path = np.array([[0, 300, np.inf], [300, 0, np.inf], [np.inf, np.inf, 0]])
    x = np.zeros((1, 10, 14))
    x[0, [0, 1, 5], 5] = 100
    x[0, 1, 0] = 100
    x[0, 5, 0] = 150
    f, n = distances(x, tree, path)
    np.testing.assert_allclose(f[0, 0], [0.2, 0.2, 0.1, 0.1])
    np.testing.assert_array_equal(n, [3, 1, 1])
    assert not f[0, 2:5].any()
    x[0, 1, 2] = 180
    f, n = distances(x, tree, path)
    assert n[1] == 0
    np.testing.assert_allclose(f[0, 0, 0], np.hypot(100, 180) / 1500)


def test_matched_features():
    x = torch.zeros((2, 17, 10, 27))
    r = torch.ones((2, 17, 10, 4))
    updated = replace((None, x, None, None), r)[1]
    assert not x.any()
    assert torch.where(updated[0, 0, 0] > 0)[0].tolist() == [16, 17, 22, 23]
    assert updated.sum() == r.sum()


def test_order_and_lifetime():
    tree = cKDTree([[0, 0, 0]])
    x = np.random.default_rng(77).normal(size=(2, 10, 14))
    x[:, :, 5] = 100
    x[0, 0, 5] = 0
    p = [2, 1, 0, 4, 3, 9, 5, 6, 7, 8]
    f, _ = distances(x, tree, np.zeros((1, 1)))
    q, _ = distances(x[:, p], tree, np.zeros((1, 1)))
    np.testing.assert_allclose(q, f[:, p])
    assert not f[0, 0].any()
