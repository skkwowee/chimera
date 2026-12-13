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


def test_swing_exclusions_and_sign():
    from next_balance import targets

    d = pd.DataFrame(dict(series=[1] * 6, demo=["a"] * 6, seconds=[10, 15, 20, 30, 10, 15]))
    d["round"] = [1, 1, 1, 1, 2, 2]
    active = np.ones((6, 10), dtype=bool)
    active[1, 7] = False
    active[2, [7, 0]] = False
    np.testing.assert_array_equal(targets(d, active), [2, 0, -1, -1, 1, -1])


def test_forecast_change():
    from advantage import transitions

    d = pd.DataFrame(
        dict(
            series=[1] * 3,
            demo=["a"] * 3,
            seconds=[10, 15, 25],
            win=[1] * 3,
            state=[0.5, 0.6, 0.9],
            relational=[0.4, 0.8, 0.9],
        )
    )
    d["round"] = 1
    h = np.zeros((3, 17, 10, 14))
    h[..., 5] = 100
    h[1, -1, :6, 0] = 250
    x = transitions(d, h)
    assert len(x) == 1 and x.quiet.iloc[0] and x.move.iloc[0] == 6
    assert np.isclose(x.relational_delta.iloc[0], 0.4)


def test_offline_replay():
    from offline import predict

    h = np.zeros((2, 17, 10, 14), dtype=np.float32)
    h[..., 5] = 100
    h[0, :, 1, 5] = 0
    h[1, :, :, 0] = np.arange(10) * 100
    p = predict(h, [10, 50], ["ancient", "mirage"])
    assert p["behavior"].shape == (2, 10, 5)
    assert np.isnan(p["behavior"][0, 1]).all()
    assert np.isfinite(p["behavior"][1]).all()
    np.testing.assert_allclose(p["balance"].sum(1), 1, atol=1e-6)
    order = [4, 3, 2, 1, 0, 7, 6, 5, 9, 8]
    q = predict(h[:, :, order], [10, 50], ["ancient", "mirage"])
    np.testing.assert_allclose(q["behavior"], p["behavior"][:, order], atol=1e-6)
    assert p["endpoint"].shape == (2, 5)
    np.testing.assert_allclose(p["endpoint"].sum(1), 1, atol=1e-6)
    for key in ["win", "balance", "endpoint"]:
        np.testing.assert_allclose(p[key], q[key], atol=1e-6)


def test_endpoint_categories():
    from terminal import labels

    d = pd.DataFrame(dict(series=[1] * 6, demo=["a"] * 6, seconds=[10] * 6, win=[0, 1, 1, 0, 1, 0]))
    d["round"] = np.arange(6)
    a = pd.DataFrame(
        dict(
            idx=d.index,
            remaining=[321, 321, 321, 320, 1, 322],
            ended=[False] * 3 + [True, True, False],
            now2=[5] * 6,
            now3=[5] * 6,
            next2=[4, 4, 5, None, None, None],
            next3=[5, 4, 4, None, None, 5],
        )
    )
    np.testing.assert_array_equal(labels(d, a, np.ones((6, 10), dtype=bool)), [0, 1, 2, 3, 4, -1])


def test_proximity_symmetry():
    from proximity import geometry

    rng = np.random.default_rng(91)
    x = rng.normal(size=(8, 10, 14))
    np.testing.assert_allclose(geometry(x), geometry(x[:, [3, 2, 0, 4, 1, 8, 9, 6, 7, 5]]), atol=1e-9)


def test_disjoint_matchups():
    from stability import disjoint

    assert disjoint({1: {"a", "b"}, 2: {"a", "c"}, 3: {"c", "d"}}) == [(1, 3)]


def test_no_signal_leaves_forecast_unchanged():
    from link import estimate

    d = pd.DataFrame(dict(series=[1, 2], fold=[0, 1], demo=["a", "b"], state=[0.25, 0.75], win=[0, 1]))
    d["round"] = 1
    result = estimate(d, np.zeros(2))
    assert result["adjusted"] == result["base"] == 0.0625
    assert result["gain"]["gain"] == 0.0
