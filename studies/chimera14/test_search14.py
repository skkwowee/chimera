import numpy as np
import pandas as pd
import torch
from joint14 import Joint, scale
from search14 import scoring, target


def test_direction_mask():
    y = np.arange(5)
    d = pd.DataFrame(dict(series=[1] * 5, fold=[1] * 5, demo=["x"] * 5))
    d["round"] = 1
    t = target(d, y, "direction")
    assert list(t) == [0, -1, 1, -1, -1]
    p = np.array([[1.0, 0.0], [0.2, 0.8], [0.5, 0.5], [0.0, 1.0], [0.8, 0.2]])
    assert scoring(d, t, np.arange(5), p).iloc[0] == 0.125


def test_fold_scaling():
    c = torch.tensor([[1.0, 3.0], [3.0, 1.0], [1e4, 1e4]])
    mean, sd = scale(c, torch.tensor([0, 1]))
    torch.testing.assert_close(mean, torch.tensor([2.0, 2.0]))
    assert (sd < 2).all()


def test_ten_player_permutation():
    torch.manual_seed(111)
    c = torch.randn(3, 39)
    x = torch.randn(3, 17, 10, 35)
    live = torch.ones(3, 10, dtype=torch.bool)
    live[:, 1] = False
    order = [4, 3, 2, 1, 0, 8, 9, 6, 5, 7]
    for kind in ["joint", "state", "snapshot"]:
        m = Joint(kind).eval()
        p, aux = m(c, x, live)
        q, other = m(c, x[:, :, order], live[:, order])
        torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)
        if aux is not None:
            torch.testing.assert_close(aux[:, order], other, atol=1e-6, rtol=1e-5)
        if kind == "snapshot":
            alt = x.clone()
            alt[:, :-1] = 0
            alt[:, -1, :, 15:19] = 100
            torch.testing.assert_close(p, m(c, alt, live)[0])
