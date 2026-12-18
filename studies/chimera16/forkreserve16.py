"""Projected support at carrier arrival with time and health assignment controls."""

import numpy as np
import pandas as pd
from forkmix16 import fit, inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from plantvalue16 import future_plant
from scipy.special import expit
from social16 import peer_index


def design(d, h):
    ix, x = inputs(d, h)
    z = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :, 0]
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    r = np.arange(len(ix))
    a = z[r[:, None], z[r, :, c].argsort(1)]
    hp = h[ix, -1, :, 5] / 100
    live = hp > 0
    peer = peer_index(live)
    support = live.copy()
    support[r, c] = False

    def counts(t, health=1.0):
        v = expit((t[:, :, None] - a) / 250) * (support * health)[:, None]
        return np.c_[v[:, :, :5].sum(2), v[:, :, 5:].sum(2)]

    time = a[r, :, c]
    horizon = time + 750
    base = x["both"]
    reserve = np.c_[base, counts(horizon)]
    return ix, dict(
        routes=base,
        arrival=np.c_[base, counts(time)],
        fixed=np.c_[base, counts(np.full_like(time, 750))],
        peer_clock=np.c_[base, counts(a[r, :, peer[r, c]] + 750)],
        reserve=reserve,
        hp=np.c_[reserve, counts(horizon, hp)],
        peer_hp=np.c_[reserve, counts(horizon, np.take_along_axis(hp, peer, axis=1))],
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, x = design(d, h)
    test = ix[ix < len(dev)]
    np.testing.assert_array_equal(test, ix[: len(test)])
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"forkmix-{split}-local.npz")
        np.testing.assert_array_equal(cache["ix"], test)
        for target, label in [
            ("win", d.win.to_numpy()),
            ("plant", np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool)),
        ]:
            raw = {k: np.full(len(test), np.nan) for k in x}
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.isin(ix, tr)
                b = np.flatnonzero(np.isin(ix, te))
                if len(b):
                    for k, v in x.items():
                        raw[k][b] = fit(v, label[ix], a, b)
            p = {}
            for k, v in raw.items():
                assert np.isfinite(v).all()
                if target == "win":
                    p[k] = cache["both"].copy()
                    p[k][test] = np.clip(p[k][test] + 0.5 * (v - raw["routes"]), 0, 1)
                else:
                    p[k] = v
            idx = np.arange(len(dev)) if target == "win" else test
            f = dev.iloc[idx]
            w = weights(f)
            y = label[idx].astype(float)
            for a, b in [("routes", k) for k in x if k != "routes"] + [
                ("peer_clock", "reserve"),
                ("reserve", "hp"),
                ("peer_hp", "hp"),
            ]:
                u = (p[a] - y) ** 2
                v = (p[b] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=target,
                        control=a,
                        model=b,
                        windows=len(idx),
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(p[b], y, w)["ece"],
                        **interval(f, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "forkreserve.csv", index=False)


if __name__ == "__main__":
    main()
