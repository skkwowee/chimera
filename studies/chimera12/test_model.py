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
