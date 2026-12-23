"""Predict deaths to a common deadline. At +16, +144 is 128 ticks away.
Also forecast equal-duration rolling deaths with identical architecture."""

import numpy as np
from crocoiteflashten16 import ROOT, board, development, fit, g, k, prepare, sample, torch
from crocoitestridenet16 import motion

FILE = ROOT / "crocoitestrideend-player-local.npz"


def deaths(z, s, h, live, deadline):
    log = k.events()["dead"]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    end = np.minimum(np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1), deadline)
    assert (end >= h).all()
    count = np.searchsorted(log, clock + end[:, None], "right") - np.searchsorted(log, clock + h[:, None], "right")
    return live & (count > 0)


def targets(z, a):
    s, h, x, live, rays = board(z)
    q, u = a["q"], a["u"]
    np.testing.assert_array_equal(np.where(live), (q, u))
    fixed = deaths(z, s, h, live, 144)
    rolling = deaths(z, s, h, live, h + 128)
    short = deaths(z, s, h, live, 80)
    np.testing.assert_array_equal(rolling[q, u], a["y"][:, 0])
    start = np.searchsorted(s, s)
    assert (h[start] == 16).all()
    np.testing.assert_array_equal(fixed[start], rolling[start])
    for v in (fixed, short):
        left = live & ~v
        print("fixed endpoint mismatch", np.any(left != left[start], axis=1).sum(), flush=True)
    return np.column_stack([v[q, u] for v in (fixed, rolling, short)]).astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    a, arm = prepare(z)
    make, flags = motion(z, a, arm)
    y = targets(z, a)
    s = a["s"][a["q"]]
    out = dict(s=a["s"], h=a["h"], q=a["q"], u=a["u"], y=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "wrong", "base", "simple", "peer", "nostride"):
            if split != "strict" and mode in ("wrong", "nostride"):
                continue
            x = arm(mode) if mode in ("base", "simple", "peer", "nostride") else make(mode)
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed).sum(0) for seed in (551, 552)], 0)
            out[split + "_" + mode] = pred
            print(split, mode, pred.mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
