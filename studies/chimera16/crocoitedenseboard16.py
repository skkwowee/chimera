"""Forecast at first sampled line. Preserve the same clock for controls
using stale positions, and value the exact subsequent damage order."""

import numpy as np
from crocoitedensescene16 import FILE as SCENE
from crocoitedenseupdate16 import FILE as UPDATE
from crocoitedenseupdate16 import ROOT, development, events, fit, g, miss, sample, torch
from crocoiteonairpair16 import at, degrees
from crocoiteonairprice16 import design

FILE = ROOT / "crocoitedenseboard-threat-local.npz"


def build(z, d):
    with np.load(UPDATE) as f, np.load(SCENE) as b:
        a = {k: f[k] for k in ("s", "w", "p", "v", "h", "y", "give", "take")}
        for k in ("s", "w", "p", "v", "h"):
            np.testing.assert_array_equal(a[k], b[k])
        x, prev, view, probe = [b[k] for k in ("x", "prev", "view", "probe")]
        vacant = f["core"][:, 3]
    s, w, p, v, h = [a[k] for k in ("s", "w", "p", "v", "h")]
    idx = np.arange(len(s))
    live = x[:, :, 5] > 0
    theta = degrees(x)
    aim = view * np.exp(-theta / 10) * (x[:, :, 14, None] <= 0)
    pressure = design(d, z, s, h, x, live, view[:, :, :, None])
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]

    def context(k, l):
        team = live & (np.arange(10) // 5 == k[:, None] // 5) & (np.arange(10) != k[:, None])
        other = live & (np.arange(10) // 5 != k[:, None] // 5) & (np.arange(10) != l[:, None])
        dist = np.linalg.norm(x[:, :, :3] - x[idx, k, None, :3], axis=2)

        def top(mat, mask):
            return (mask * mat).max(1)

        return np.c_[
            top(aim[idx, :, l], team),
            top(aim[idx, :, k], other),
            top(aim[idx, k], other),
            top(np.exp(-dist / 400), team),
            top(np.exp(-dist / 400), other),
            top(view[idx, :, l], team),
            top(view[idx, :, k], other),
        ]

    allies = np.c_[context(w, p), context(p, w)]

    def base(pose, last):
        def player(k, l):
            u = pose[idx, k]
            return np.c_[
                u[:, 5:8],
                u[:, 8].clip(0, 30),
                u[:, 9:12],
                u[:, 14] > 0,
                np.linalg.norm(u[:, :3] - last[idx, k, :3], axis=1),
                miss(u, pose[idx, l], 0, 0),
            ]

        return np.c_[
            h,
            w == v,
            w < 5,
            vacant,
            np.linalg.norm(pose[idx, w, :3] - pose[idx, p, :3], axis=1),
            player(w, p),
            player(p, w),
            (pose[:, :5, 5] > 0).sum(1),
            (pose[:, 5:, 5] > 0).sum(1),
        ]

    fresh = base(x, prev)
    old = base(at(z, 32)[s], at(z, 24)[s])
    old_view = z["view"][s, 7]
    old_x = at(z, 32)[s]
    prior = design(d, z, s, np.full_like(s, 32), old_x, old_x[:, :, 5] > 0, old_view[:, :, :, None])
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    gone = count("dead", h[:, None], end[:, None], clock) > 0
    margin = np.sign((gone[:, 5:].sum(1) - gone[:, :5].sum(1)) * np.where(w < 5, 1, -1)) + 1
    order = np.where(a["give"] < a["take"], 1, np.where(a["give"] > a["take"], 2, 0))
    joint = 3 * margin + order
    y = np.c_[a["y"], np.eye(9)[joint]].astype("f")
    a.update(
        joint=joint,
        margin=margin,
        order=order,
        pressure=pressure,
        prior=prior,
        allies=allies,
        fresh=fresh,
        old=old,
        projection=probe[:, 0].reshape(len(s), -1),
    )

    def make(mode):
        return np.c_[
            old if mode == "stale" else fresh,
            allies * (mode not in ("bare", "stale", "alone")),
            probe[:, int(mode == "reverse")].reshape(len(s), -1) * (mode not in ("bare", "stale", "none")),
        ].astype("f")

    return a, make, y


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make, y = build(z, d)
    s = a["s"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "alone", "reverse", "bare", "stale"):
            if split != "strict" and mode in ("alone", "reverse"):
                continue
            pred = np.mean([fit(make(mode), y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (214, 215)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
