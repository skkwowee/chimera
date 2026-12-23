"""Forecast future HP fraction, death and survival per living player."""

import numpy as np
from crocoitelapisnet16 import build, development, fit, g, torch
from crocoitelapisraw16 import FILE as RAW
from crocoitelapisraw16 import ROOT, sample

FILE = ROOT / "crocoitephenakitenet-local.npz"
TICKS = np.array([64, 96, 128, 160])


def valid(z, s):
    return (z["remaining"][s, None] > TICKS) & (z["t"][s, None] + TICKS < z["plant"][s, None])


def inputs(z, a, make):
    s = a["s"]
    q, u = np.where(a["live"])
    ix = a["q"] * 10 + a["u"]
    order = np.searchsorted(ix, q * 10 + u)
    same = np.arange(10) // 5 == u[:, None] // 5
    pose = z["x"][s[q], 8]
    live = a["live"][q]
    allies = live & same & (np.arange(10) != u[:, None])
    hp = pose[:, :, 5]
    own = pose[np.arange(len(q)), u]
    dist = np.linalg.norm(pose[:, :, :3] - own[:, None, :3], axis=2)
    state = np.c_[
        own[:, 5:8],
        own[:, 8].clip(0, 30),
        own[:, 9:12],
        own[:, 14] > 0,
        u < 5,
        u == z["p"][s[q]],
        (hp * allies).sum(1),
        (hp * ~same).sum(1),
        np.where(allies, dist, 1e5).min(1),
    ]

    def design(mode):
        x = make(mode)
        count = np.bincount(ix, minlength=10 * len(s))[q * 10 + u]
        idx = order[:, None] + np.arange(5)
        keep = np.arange(5) < count[:, None]
        idx = np.where(keep, idx, order[:, None])
        rival = a["v"][idx]
        assert np.all(ix[idx] == (q * 10 + u)[:, None])
        gap = np.take_along_axis(dist, rival, axis=1)
        risk = 1 / (gap + 100) + 0.01 * x[idx, -9:-6].mean(2) + 0.01 * x[idx, -12:-9].mean(2)
        best = idx[np.arange(len(q)), np.where(keep, risk, -1).argmax(1)]
        pool = (x[idx] * keep[:, :, None]).sum(1) / count[:, None]
        block = np.c_[x[best], pool]
        if mode == "state":
            block *= 0
        return np.c_[state, block].astype("f")

    return q, u, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    q, u, design = inputs(z, a, make)
    s = a["s"]
    with np.load(RAW) as b:
        np.testing.assert_array_equal(s, b["s"])
        hp = b["x"][:, ::4, :, 5].clip(0, 100)
        np.testing.assert_array_equal(hp[:, 0] > 0, a["live"])
        front = hp[q, 0, u]
        future = hp[q, 1:, u]
        labels = np.c_[1 - future / front[:, None], future == 0]
        assert labels.min() >= 0
    extra = np.column_stack(
        [
            np.bincount(a["q"] * 10 + a["u"], weights=a["y"][:, j], minlength=10 * len(s))[q * 10 + u] > 0
            for j in (4, 8, 9, 10)
        ]
    )
    y = np.c_[labels, extra].astype("f")
    ok = valid(z, s)
    print(len(y), y.mean(0), ok.sum(0), flush=True)
    out = dict(s=s, q=q, u=u, hp=hp, y=y, ok=ok)
    designs = {
        mode: design(mode) for mode in ("full", "state", "base", "solo", "wrong", "mute", "silent", "stale", "reverse")
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*designs.items(), ("direct", designs["full"])]:
            target = y.copy()
            if mode == "direct":
                target[:, 8:] = 0
            out[split + "_" + mode] = (
                fit(x, target, tr[:, s[q]] & ok[q, -1], te[:, s[q]], 839, True).sum(0).reshape(y.shape)
            )
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
