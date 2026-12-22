"""Cobaltite. Transfer contest probabilities to strict development T wins.

Fit logistic prices for no contest, contest by each CT without killing
the T, that kill with no recorded trade and with a trade. Integrate over
16 states. Transfer half the change from direct to sequence contest
probabilities to Chrysoberyl's held forecasts. Clip inconsistent direct
heads to their parent mass. Also price CT survival, direction and carrier
kills in separate runs. No held forecasts enter training. Primary
conversion shift on preplant reads weighted equally per round.
"""

import numpy as np
import pandas as pd
from cobaltitefire16 import path, read, rotate, truth
from zunyitevalue16 import (
    OUT,
    danger,
    development,
    expit,
    features,
    fit,
    intercept,
    labels,
    lanes,
    lanescores,
    load,
    prepare,
    probe,
    rounds,
    run,
    saved,
    scale,
    stages,
    targets,
)


def anchor():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)

    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, _ = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    cover = lanescores(z, u, data)["screen"]
    stage, _, _ = labels(z, u)
    g = load("lazulitebank-labels", u[~post])
    np.testing.assert_array_equal(g["win_t"], y[~post])
    b = load("cassiteriteflow-events", u[~post])
    truth = np.zeros((len(u), 2, 6))
    truth[~post] = stages(np.concatenate([g["y"][..., :1], b["y"]], axis=2).astype(float))
    assert truth.min() == 0 and truth.max() == 1
    np.testing.assert_array_equal(truth[~post].sum((1, 2)), g["a"] < 10)
    np.testing.assert_array_equal(truth[~post, :, 1].sum(1), (g["a"] == b["who"]) & (g["a"] < 10))
    np.testing.assert_array_equal(truth[~post, 0].sum(1), g["a"] < 5)
    np.testing.assert_array_equal(
        truth[~post, :, 3].sum(1), (b["gone"] == g["a"]) & (b["who"] < 10) & (b["who"] == g["reply"])
    )

    p, _, _ = run(z, d, u, "strict", prepared, paths, plant, other, coarse, cover, stage, g, truth)
    m = prepared[4]
    base = np.c_[m["material"], m["access"], m["aim"][:, :7], coarse]
    return z, u[~post], base[~post], p["sequence"][~post], m["count"][~post]


def main():
    o = read()
    z, u, base, start, count = anchor()
    np.testing.assert_array_equal(o["u"], u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    np.testing.assert_array_equal(1 - y, o["win"])
    with np.load(path("fire")) as f:
        np.testing.assert_array_equal(f["u"], u)
        seq = f["relay"][..., :13].astype(float) / 65535
        direct = f["direct"][..., 13:].astype(float) / 65535
    n = len(u)
    row = np.arange(n)[:, None]
    order = z["order"][u][:, 5:]
    pose = z["pos"][u, 2][row, order]
    with np.load(OUT / "sugilitebank-dev-local.npz") as f:
        np.testing.assert_array_equal(z["r"][u], f["r"][u])
        site = np.minimum(f["main"][u][row, order, 3], f["alt"][u][row, order, 3])
    ctx = np.stack(
        np.broadcast_arrays(
            np.ones((n, 5)),
            (count[:, 0] - count[:, 1])[:, None],
            (count[:, 0] == 1)[:, None],
            (count[:, 1] == 1)[:, None],
            pose[..., 5] / 100,
            pose[..., 7] / 6000,
            np.exp(-site / 700),
            o["kit"][:, 2, 5:, 3],
        ),
        -1,
    )
    outputs = dict(anchor=start)
    for name, ix in [("kill", [0, 5, 7]), ("live", [0, 8]), ("defend", [0, 3]), ("drop", [0, 5, 6])]:

        def parts(p, ix=ix):
            a = np.minimum.accumulate(p[..., ix], axis=-1)
            a = a / a[..., 0].sum(1).clip(1)[:, None, None]
            return a - np.pad(a[..., 1:], ((0, 0), (0, 0), (0, 1)))

        obs = parts(truth(o).astype(float))
        unit = (ctx[:, :, None, :, None] * np.eye(len(ix))[None, None, :, None, :]).reshape(n, 5, len(ix), -1)
        label = (unit * obs[..., None]).sum((1, 2))
        prices = np.full_like(obs, np.nan)
        for tr, te in zip(*z["strict"], strict=True):
            t, v = tr[u], te[u]
            a = intercept(scale(base, t))
            w = fit(np.c_[a[t], 3 * label[t]], y[t], 180)
            at = (a[v] @ w[: a.shape[1]])[:, None, None]
            prices[v] = expit(at + 3 * unit[v] @ w[a.shape[1] :]) - expit(at)
        assert np.isfinite(prices).all()
        left, right = parts(seq), parts(direct)

        def transfer(q, prices=prices, right=right):
            return (start + 0.5 * ((q - right) * prices).sum((1, 2))).clip(0, 1)

        outputs[name] = transfer(left)
        if name == "kill":
            other = rotate(o["live"])[:, 5:] % 5
            outputs["wrong"] = transfer(left[row, other] * o["live"][:, 5:, None])
            outputs["rate"] = transfer(
                right * (left.sum((1, 2), keepdims=True) / right.sum((1, 2), keepdims=True).clip(1.0e-9))
            )
            mass = right.sum(2, keepdims=True)
            outputs["who"] = transfer(
                np.where(mass > 0, right * (left.sum(2, keepdims=True) / mass.clip(1.0e-9)), left)
            )
            outputs["mirror"] = (2 * start - outputs["kill"]).clip(0, 1)
    rows = []
    for k in [v for v in outputs if v != "anchor"]:
        for ref in ["anchor"] + (["wrong", "who", "rate"] if k == "kill" else []):
            for tag, use in dict(all=np.ones(n, bool), escort=o["group"].sum(1) > 1).items():
                rounds(rows, "strict", use, tag, outputs, k, ref, y, fr, o["r"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cobaltiteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
