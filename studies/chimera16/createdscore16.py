"""Estimate incremental development value of creating space and using it."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    x = h[:, -1]
    live = x[:, :, 5] > 0
    peer = peer_index(live)
    pre = x[:n, 0, 13] == 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]
    cache = np.load(OUT / "territorycheck-local.npz")
    share = cache["marginal"]
    v = cache["val"][:, 2, 0]
    net = v[:, 0] - v[:, 1]

    def diff(z):
        return z[:, :5].sum(1).astype(float) - z[:, 5:].sum(1)

    base = np.c_[
        context(d, h)[1],
        diff(inv[:, :, 6]),
        diff(inv[:, :, 6:10].any(2)),
        diff(live) == 0,
        net,
        net * x[:, 0, 13, None],
    ]
    gun = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    e = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1, 0]
    step = e[:, -4:].any(1)
    moving = np.linalg.norm(np.diff(h[:, -5:, :, :2], axis=1), axis=3).max(1) > 70
    dist = np.linalg.norm(h[:, -5, :, :2] - x[:, :, :2], axis=2).clip(0, 500) / 500
    features = np.dstack([x[:, :, 5] / 100, x[:, :, 7] / 5000, gun, step, inv[:, :, 0], inv[:, :, 6]])

    def pack(z, m=share):
        return diff(m[:, :, None] * z)

    def swap(z):
        a = features.copy()
        a[:, :, 3] = z
        return np.c_[base, pack(a)]

    full = swap(step)
    models = dict(
        full=full,
        older=swap(e[:, :4].any(1)),
        moving=swap(moving),
        speed=swap(dist),
        plus=np.c_[full, diff(dist * share)],
        peer_motion=np.c_[full, diff(dist * np.take_along_axis(share, peer, axis=1))],
    )
    spaces = np.load(OUT / "createdspace-local.npz")

    def gain(key):
        return diff(spaces[key]) * 25

    common = np.c_[full, gain("after_all")]
    models["open"] = common
    for cue in ("draw", "trend", "wrong"):
        models[cue] = np.c_[common, gain("after_step_" + cue), gain("after_gun_" + cue)]
    models["prior"] = np.c_[common, gain("before_step_draw"), gain("before_gun_draw")]
    models["geometry"] = np.c_[common, gain("after_moving_draw"), gain("after_seen_draw")]
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        raw = np.load(OUT / f"territoryscore-{split}-local.npz")
        p = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in models.items():
                p[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        np.testing.assert_allclose(p["full"], raw["player"], atol=1e-8)
        ref = mix["pressure_player"]
        preds = {}
        for k, z in p.items():
            a = "open" if k in ("draw", "trend", "wrong", "prior", "geometry") else "full"
            pred = np.clip(mix["pressure"] + 0.5 * (z - raw["state"]), 0, 1)
            preds[k] = pred
            base = np.clip(mix["pressure"] + 0.5 * (p[a] - raw["state"]), 0, 1)
            assert np.isfinite(pred).all()
            loss = (pred - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    baseline=a,
                    brier=w @ loss,
                    ece=score(pred, y[:n], w)["ece"],
                    vs_full=w @ ((ref - y[:n]) ** 2 - loss),
                    **interval(dev, w, (base - y[:n]) ** 2 - loss),
                )
            )
        for k in ("full", "draw", "moving"):
            pred = np.where(pre, preds[k], mix["pressure"])
            loss = (pred - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model="pre_" + k,
                    baseline="incumbent",
                    brier=w @ loss,
                    ece=score(pred, y[:n], w)["ece"],
                    vs_full=w @ ((ref - y[:n]) ** 2 - loss),
                    **interval(dev, w, (mix["incumbent"] - y[:n]) ** 2 - loss),
                )
            )
        np.savez(OUT / f"createdscore-{split}-local.npz", **preds)
    pd.DataFrame(rows).to_csv(OUT / "createdscore.csv", index=False)


if __name__ == "__main__":
    main()
