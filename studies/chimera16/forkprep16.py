"""Separate likely ongoing plants from preparation without a begin-plant event.

A proxy requires C4 held and zone occupancy at two successive samples,
with <=5 units displacement. A prepared carrier holds C4 elsewhere or
is moving/newly stationary inside. Only past features enter fits. Plant
timing is a retrospective label and cannot establish actual intent.
"""

import numpy as np
import pandas as pd
from forkmix16 import OUT, development, fit, folds, future_plant, inputs, interval, load_forecasts, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, fields = inputs(d, h)
    test = ix[ix < n]
    base = fields["both"]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -5:, :5, 0]
    c = inv[:, -1].argmax(1)
    r = np.arange(len(ix))
    kind = np.load(OUT / "readystate-local.npy")[ix, :, :, 0]
    held = (kind[r, :, c] == 3) & (inv[r, :, c] > 0)
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[ix, -5:, :5][r, :, c] > 0
    np.testing.assert_array_equal(zone[:, -1], base[:, 2])
    xyz = h[ix, -5:, :5, :3][r, :, c]
    stopped = np.linalg.norm(np.diff(xyz, axis=1), axis=-1) <= 5
    active = held & zone
    engaged = active[:, 1:] & active[:, :-1] & stopped

    def indicators(t):
        return np.c_[engaged[:, t], active[:, t] & ~engaged[:, t], held[:, t] & ~zone[:, t]]

    prep = indicators(-1)
    earlier = indicators(-4)
    group = np.select(prep.T, ["stationary_zone", "other_zone", "outside"], default="unequipped")
    x = dict(
        routes=base,
        held=np.c_[base, held[:, -1]],
        proxy=np.c_[base, prep[:, 0]],
        prep=np.c_[base, prep[:, 1:]],
        both=np.c_[base, prep],
        earlier=np.c_[base, earlier],
    )
    delay = np.load(OUT / "objective-labels-local.npy")[ix, :, 0].max(1)
    late = future_plant(d)[ix].astype(bool)
    y = d.win.to_numpy()[ix]
    rows = []
    for role in np.unique(group):
        use = (group == role) & (ix < n)
        print(
            role,
            use.sum(),
            "by 3.5s",
            ((delay > 0) & (delay <= 224) & use).sum(),
            "by 5s",
            ((delay > 0) & use).sum(),
            "5-10s",
            (late & use).sum(),
            "wins",
            y[use].sum(),
            flush=True,
        )
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"forkmix-{split}-local.npz")
        np.testing.assert_array_equal(cache["ix"], test)
        for target, label in [("win", y), ("plant", (delay > 0) | late), ("later", late)]:
            raw = {k: np.full(len(test), np.nan) for k in x}
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.isin(ix, tr)
                b = np.flatnonzero(np.isin(ix, te))
                if not len(b):
                    continue
                assert not np.intersect1d(tr, te).size
                for k, v in x.items():
                    raw[k][b] = fit(v, label, a, b)
            pred = {}
            for k, v in raw.items():
                assert np.isfinite(v).all()
                if target == "win":
                    pred[k] = cache["both"].copy()
                    pred[k][test] = np.clip(pred[k][test] + 0.5 * (v - raw["routes"]), 0, 1)
                else:
                    pred[k] = v
            frame = dev if target == "win" else dev.iloc[test]
            w = weights(frame)
            obs = frame.win.to_numpy() if target == "win" else label[: len(test)].astype(float)
            for a, b in [
                ("routes", "held"),
                ("routes", "proxy"),
                ("routes", "prep"),
                ("routes", "both"),
                ("held", "both"),
                ("proxy", "both"),
                ("earlier", "both"),
            ]:
                l = (pred[a] - obs) ** 2
                m = (pred[b] - obs) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=target,
                        control=a,
                        model=b,
                        windows=len(frame),
                        reference=w @ l,
                        brier=w @ m,
                        ece=score(pred[b], obs, w)["ece"],
                        **interval(frame, w, l - m),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "forkprep.csv", index=False)
    print(out[(out.split == "maps")].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
