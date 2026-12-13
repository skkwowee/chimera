import numpy as np
import pandas as pd
import torch
from model import TeamModel, features
from score import summarize


def test_invariance():
    torch.manual_seed(22)
    h = torch.randn(3, 17, 10, 14)
    h[..., 5] = 100
    h[..., 9] = 1
    h[..., 13] = 0
    h[:, :, 4, 5] = 0
    order = [2, 1, 0, 4, 3, 9, 5, 6, 7, 8]

    def run(x):
        return net(*features(x, torch.ones(3), torch.zeros(3, 8)))

    for kind in ["state", "snapshot", "history", "multi"]:
        net = TeamModel(kind).eval()
        w, a = run(h)
        v, b = run(h[:, :, order])
        torch.testing.assert_close(w, v, atol=1e-6, rtol=1e-5)
        if a is not None:
            torch.testing.assert_close(a[:, order], b, atol=1e-6, rtol=1e-5)
        if kind in ["state", "snapshot"]:
            alternate = h.clone()
            alternate[:, :-1] = 0
            torch.testing.assert_close(w, run(alternate)[0])


def test_round_balance():
    d = pd.DataFrame(dict(fold=[1] * 4, series=[1, 1, 1, 2], demo=["a", "a", "a", "b"], x=[1, 1, 0, 0]))
    d["round"] = [1, 1, 2, 1]
    assert np.isclose(summarize(d, ["x"]).x.mean(), 0.25)


def test_relationships_and_pairs():
    from expand import pair, relations

    assert pair("mouz-vs-vitality-m1-mirage") == pair("vitality-vs-mouz-m2-dust2")
    h = torch.zeros(2, 17, 10, 14)
    h[..., 5] = 100
    h[:, :, 1:5, 0] = 750
    h[:, :, 5:, 0] = 1500
    result = relations(h)
    assert result.shape == (2, 17, 10, 12)
    assert (result[:, :, 0, 1] == 0.5).all() and (result[:, :, 0, 7] == 1).all()
    h[:, :, 1:5, 5] = 0
    assert (relations(h)[:, :, 0, 0] == 0).all()
    assert not relations(h)[:, :, 1:5].any()


def test_fold_exclusion():
    from expand import split

    d = pd.DataFrame(dict(fold=[0, 1, -1, -1], pair=["a", "b", "a", "c"], series=[1, 2, 3, 4], event=[1, 2, 3, 4]))
    tr, te = split(d, 0)
    assert list(tr) == [1, 3] and list(te) == [0]
