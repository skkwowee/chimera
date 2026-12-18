"""Development ablations of territory-weighted player attributes."""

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
    y = d.win.to_numpy()
    np.testing.assert_array_equal(dev.win, y[:n])
    w = weights(dev)
    cache = np.load(OUT / "territorycheck-local.npz")
    val = cache["val"][:, 2, 0]
    m = cache["marginal"]
    x = h[:, -1]
    live = x[:, :, 5] > 0
    peer = peer_index(live)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]

    def diff(v):
        return v[:, :5].sum(1).astype(float) - v[:, 5:].sum(1)

    v = val[:, 0] - val[:, 1]
    dense = np.c_[
        context(d, h)[1], diff(inv[:, :, 6]), diff(inv[:, :, 6:10].any(2)), diff(live) == 0, v, v * x[:, 0, 13, None]
    ]
    shots = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0].any(1)
    acts = np.dstack([x[:, :, 5] / 100, x[:, :, 7] / 5000, shots, step, inv[:, :, 0], inv[:, :, 6]])
    proper = diff(m[:, :, None] * acts)
    wrong = diff(np.take_along_axis(m, peer, axis=1)[:, :, None] * acts)
    groups = dict(hp_gear=[0, 1], shots=[2], steps=[3], carrier=[4], awp=[5], sound=[2, 3])
    models = {}
    for name, ids in groups.items():
        ix = np.isin(np.arange(acts.shape[-1]), ids)
        models["only", name] = np.c_[dense, proper[:, ix]]
        models["drop", name] = np.c_[dense, proper[:, ~ix]]
        models["rotate", name] = np.c_[dense, np.where(ix, wrong, proper)]
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        raw = np.load(OUT / f"territoryscore-{split}-local.npz")
        ref = mix["pressure_dense"]
        full = mix["pressure_player"]
        state = raw["state"]
        pressure = mix["pressure"]

        def combine(p, pressure=pressure, state=state):
            return np.clip(pressure + 0.5 * (p - state), 0, 1)

        for key in ("dense", "player", "peer"):
            np.testing.assert_allclose(combine(raw[key]), mix["pressure_" + key], atol=1e-9)
        preds = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in models.items():
                preds[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]

        def record(test, name, base, p, split=split):
            assert np.isfinite(p).all()
            gain = (base - y[:n]) ** 2 - (p - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    test=test,
                    trait=name,
                    baseline=w @ (base - y[:n]) ** 2,
                    brier=w @ (p - y[:n]) ** 2,
                    ece=score(p, y[:n], w)["ece"],
                    **interval(dev, w, gain),
                )
            )

        record("only", "all", ref, full)
        record("rotate", "all", mix["pressure_peer"], full)
        for (test, name), p in preds.items():
            if test == "only":
                record(test, name, ref, combine(p))
            else:
                record(test, name, combine(p), full)
    pd.DataFrame(rows).to_csv(OUT / "territorytrait.csv", index=False)


if __name__ == "__main__":
    main()
