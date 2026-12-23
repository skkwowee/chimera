"""Frozen-map changes conditional on a specific pair being removed in a trade."""

import numpy as np
from crocoiteeuclasegalefield16 import ITEMS, ROUTE
from crocoiteeuclasepearldata16 import load, path, rotate


def center(a, q, side):
    group = q * 2 + side
    count = np.bincount(group)
    value = np.stack([np.bincount(group, weights=v)[group] / count[group] for v in a.T], 1)
    return a - value


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        q, i, j = f["q"], f["i"], f["j"]
    live = b["alive"]
    x = z["x"][b["s"], 4]
    with np.load(ITEMS) as f:
        inv = f["inv"][:, 1].astype(float)
    with np.load(ROUTE) as f:
        site = f["now"][..., 0].astype(float)
    kit = np.dstack(
        [
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            x[:, :, 7] / 4500,
            inv[:, :, 1:6].sum(2) / 3,
            inv[:, :, 6:10].sum(2),
            inv[:, :, 10],
        ]
    )
    assert np.isfinite(kit).all()
    idx = np.arange(10)
    side = i // 5
    swap = rotate(live)

    def features(v, w):
        t = np.minimum(v, w)
        c = np.maximum(v, w)
        remain = live[q] & (idx != v[:, None]) & (idx != w[:, None])

        def near(a):
            return np.exp(-np.linalg.norm(x[q, :, :3] - x[q, a, None, :3], axis=-1) / 900) * remain

        left, right = near(t), near(c)
        recover = left[:, :5].max(1)
        risk = left[:, 5:].max(1)
        access = site[q] * remain[:, :, None]
        a, d = access[:, :5], access[:, 5:]
        diff = a.sum(1) - d.sum(1)
        pressure = a.max(1) - d.max(1)
        objective = np.c_[diff.max(1), pressure.max(1), (a.sum(1) * d.sum(1)).sum(1)]
        carrier = inv[q, t, 0]
        bomb = np.c_[carrier, carrier * (1 - recover), carrier * risk]
        # Positive values mean equipment removed from CT exceeds that lost by T.
        gear = kit[q, c] - kit[q, t]
        zone = np.c_[
            recover - risk,
            right[:, :5].max(1) - right[:, 5:].max(1),
            left[:, :5].sum(1) - left[:, 5:].sum(1),
            right[:, :5].sum(1) - right[:, 5:].sum(1),
        ]
        role = (kit[q, w] - kit[q, v]) * np.where(side == 0, 1, -1)[:, None]
        np.testing.assert_allclose(role, gear)
        return dict(gear=gear, bomb=bomb, site=objective, zone=zone, all=np.c_[gear, bomb, objective, zone])

    out = {k: center(v, q, side) for k, v in features(i, j).items()}
    out["wrong"] = center(features(swap[q, i], swap[q, j])["all"], q, side)
    print(len(q), out["all"].shape, np.max(abs(out["all"])))
    np.savez(path("value"), **out)


if __name__ == "__main__":
    main()
