"""Separate mere teammate proximity from angle, line, closing motion
and emission features. The same live candidates enter every arm."""

import numpy as np
from crocoiteonairpair16 import degrees, events
from crocoitetrioreply16 import EDGE, ROOT, K, R, V, development, fit, g, read, sample, torch
from crocoitetrioreply16 import FILE as OLD

FILE = ROOT / "crocoitetriogap-space-local.npz"


def make(z, a, r, j):
    s, h = [a[k] for k in ("s", "h")]
    x = z["x"][s, np.searchsorted(z["off"], h)]
    prev = z["x"][s, np.searchsorted(z["off"], h - 8)]
    p, q, w = R[j], V[j, None], K[j, None]
    row = r[:, None]

    def distance(pose, lhs, rhs):
        return np.linalg.norm(pose[row, lhs, :3] - pose[row, rhs, :3], axis=2)

    gap = distance(x, p, q)
    enemy = distance(x, p, w)
    direct = distance(x, q, w)

    def scale(d):
        return [np.exp(-d / t) for t in (200, 600, 1500)]

    ray = z["view"][s, np.searchsorted(z["hs"], h)]
    veil = z["veil"][s, np.searchsorted(z["hs"], h)]
    alpha = degrees(x)
    before = degrees(prev)

    def sight(l, rhs):
        theta = alpha[row, l, rhs]
        see = ray[row, l, rhs]
        return [see, veil[row, l, rhs], np.exp(-theta / 30), np.exp(-theta / 10) * see]

    shape = gap.shape
    team = scale(gap)
    cross = [
        *scale(enemy),
        np.broadcast_to(np.exp(-direct / 650), shape),
        ((direct**2 + enemy**2 - gap**2) / (2 * direct * enemy).clip(1)).clip(-1, 1),
    ]
    line = [*sight(p, w), *sight(w, p), x[row, p, 14] > 0, x[row, p, 5] / 100, x[row, p, 7] / 4500]
    motion = [
        ((distance(prev, p, q) - gap) / 30).clip(-2, 2),
        ((distance(prev, p, w) - enemy) / 30).clip(-2, 2),
        ((before[row, p, w] - alpha[row, p, w]) / 30).clip(-2, 2),
        np.linalg.norm(x[row, p, :3] - prev[row, p, :3], axis=2).clip(0, 60) / 30,
    ]
    count = events(z)
    base = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]

    def event(name):
        c = count(name, h[:, None] - 16, h[:, None], base)
        return [c[row, p].clip(0, 3), np.broadcast_to(c[row, w].clip(0, 3), shape)]

    blocks = [
        np.stack(cols, 2).astype("f")
        for cols in (team, cross, line, motion, event("shot"), event("step"), event("take"))
    ]

    def design(mode):
        keep = dict(
            gap=[0],
            space=[0, 1],
            view=[0, 1, 2],
            move=[0, 1, 2, 3],
            full=list(range(7)),
            without=[1, 2, 3, 4, 5, 6],
            mute=[0, 1, 2, 3, 6],
        )
        return np.concatenate([b * (k in keep[mode]) for k, b in enumerate(blocks)], axis=2)

    return design


def main():
    torch.use_deterministic_algorithms(True)
    a = read()
    z = sample()
    d = development()[0]
    with np.load(OLD) as f:
        r, j = f["r"], f["j"]
    with np.load(EDGE) as f:
        s, pair, slot, live = [f[k] for k in ("s", "pair", "slot", "live")]
    allowed = live[r[:, None], R[j]]
    selected = pair[r] == j
    design = make(z, a, r, j)
    save = dict(r=r, j=j)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        train = tr[:, s[r]] & selected
        test = te[:, s[r]]
        for mode in ("gap", "space", "view", "move", "full", "without", "mute"):
            if split != "strict" and mode in ("mute", "without"):
                continue
            x = design(mode)
            p = fit(x, allowed, slot[r], train, test, 441, 220)
            save[split + "_" + mode] = p[:, :4].copy()
            print(split, mode, p[selected, 4].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
