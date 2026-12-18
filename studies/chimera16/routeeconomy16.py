"""Preplant winner interactions with map control, conditional on player activity."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def features(d, h):
    cache = np.load(OUT / "territorycheck-local.npz")
    m = cache["marginal"]
    actual, shift = cache["val"][:, 2].transpose(1, 0, 2, 3)
    x = h[:, -1]
    live = x[:, :, 5] > 0
    pre = x[:, 0, 13] == 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]

    def diff(v):
        return v[:, :5].sum(1).astype(float) - v[:, 5:].sum(1)

    v = actual[:, 0] - actual[:, 1]
    alt = shift[:, 0] - shift[:, 1]
    shots = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    steps = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0].any(1)
    acts = np.dstack([x[:, :, 5] / 100, x[:, :, 7] / 5000, shots, steps, inv[:, :, 0], inv[:, :, 6]])
    core = np.c_[
        context(d, h)[1],
        diff(inv[:, :, 6]),
        diff(inv[:, :, 6:10].any(2)),
        diff(live) == 0,
        v,
        v * x[:, 0, 13, None],
        diff(m[:, :, None] * acts),
    ]
    counts = live.reshape(-1, 2, 5).sum(2)
    strength = (x[:, :, 7] * live).reshape(-1, 2, 5).sum(2) / counts.clip(min=1) / 5000
    spread = strength[:, 0] - strength[:, 1]
    clock = d.seconds.to_numpy() / 100
    groups = dict(
        clock=np.c_[clock - 0.5, (clock - 0.65).clip(min=0) * 2],
        buy=np.c_[strength.mean(1) - 0.7, spread, abs(spread)],
        live=np.c_[counts.sum(1) / 10 - 0.75, diff(live) / 4, abs(diff(live)) / 4],
    )
    # Match main effects, including nonlinear count and equipment terms, across contrasts.
    state = np.column_stack(list(groups.values())) * pre[:, None]
    base = np.c_[core, state]
    models = dict(base=base)

    def cross(a, b):
        return (a[:, :, None] * b[:, None, :]).reshape(len(d), -1)

    for k, z in groups.items():
        models[k] = np.c_[base, cross(v, z * pre[:, None])]
    models["clock_shift"] = np.c_[base, cross(alt, groups["clock"])]
    models["clock_area"] = np.c_[base, cross(v[:, :1], groups["clock"])]
    models["clock_linear"] = np.c_[base, cross(v, groups["clock"][:, :1])]
    models["all"] = np.c_[base, cross(v, state)]
    models["area"] = np.c_[base, cross(v[:, :1], state)]
    models["shift"] = np.c_[base, cross(alt, state)]
    models["activity"] = np.c_[base, cross(diff(m[:, :, None] * acts[:, :, 2:4]), state)]
    return models, pre


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    np.testing.assert_array_equal(y[:n], dev.win)
    w = weights(dev)
    models, pre = features(d, h)
    p = pre[:n]
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["pressure_player"]
        raw = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in models.items():
                raw[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        for k, q in raw.items():
            assert np.isfinite(q[p]).all()
            pred = ref.copy()
            pred[p] = np.clip(ref[p] + 0.5 * (q[p] - raw["base"][p]), 0, 1)
            loss = (pred - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            assert (gain[~p] == 0).all()
            omit = [np.average(gain, weights=w * (dev["map"] != name)) for name in dev["map"].unique()]
            rows.append(
                dict(
                    split=split,
                    model=k,
                    brier=w @ loss,
                    ece=score(pred, y[:n], w)["ece"],
                    pre_gain=w @ gain / w[p].sum(),
                    omit_min=min(omit),
                    omit_max=max(omit),
                    **interval(dev, w, gain),
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "routeeconomy.csv", index=False)
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
