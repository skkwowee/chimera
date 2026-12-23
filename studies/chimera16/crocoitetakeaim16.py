"""At +32 estimate access to either side of cover. Measure heading
change to a fixed bearing, aligned to emissions in two 16-tick windows.
These are demo associations, not auditory or visual perception."""

import numpy as np
from crocoitetakeedge16 import FILE as EDGE
from crocoitetakenet16 import ROOT, at, degrees, development, events, fit, g, prepare, sample, torch

FILE = ROOT / "crocoitetakeaim-response-local.npz"


def build(z):
    a, make = prepare(z)
    s, w, p, v = [a[k] for k in ("s", "w", "p", "v")]
    with np.load(EDGE) as f:
        for k in ("s", "w", "p"):
            np.testing.assert_array_equal(a[k], f[k])
        field, speed = f["field"], f["speed"]
    toward = np.where(speed[:, :, None] >= 0, field[:, :, 0], field[:, :, 1])
    away = np.where(speed[:, :, None] >= 0, field[:, :, 1], field[:, :, 0])
    side = np.c_[field.any(2).reshape(len(s), -1), abs(speed)]
    aligned = np.c_[
        (toward * abs(speed[:, :, None])).reshape(len(s), -1), (away * abs(speed[:, :, None])).reshape(len(s), -1)
    ]
    count = events(z)
    x = at(z, 32)[s]
    idx = np.arange(len(w))
    mates = (np.arange(10) // 5 == p[:, None] // 5) & (np.arange(10) != p[:, None]) & (x[:, :, 5] > 0)
    gap = np.linalg.norm(x[:, :, :3] - x[idx, w, None, :3], axis=2)
    wrong = np.where(mates, gap, np.inf).argmin(1)
    wrong = np.where(mates.any(1), wrong, p)

    def key(k):
        return (100 * z["r"][s].astype(np.int64) + k) * 10**7 + z["t"][s]

    def changes(h):
        pose = at(z, h)[s]
        earlier = pose.copy()
        earlier[:, :, 3:5] = at(z, h - 16)[s, :, 3:5]
        turn = degrees(earlier)[idx, w, p] - degrees(pose)[idx, w, p]
        movement = pose[idx, w, :3] - at(z, h - 16)[s, w, :3]
        return np.c_[
            turn,
            np.linalg.norm(movement, axis=1),
            pose[idx, w, 14] > 0,
            z["view"][s, np.searchsorted(z["hs"], h), w, p],
        ]

    steps = [changes(h) for h in (16, 32)]

    def cue(k, h):
        d = np.linalg.norm(at(z, h)[s, w, :3] - at(z, h)[s, k, :3], axis=1)
        emission = np.column_stack([count(name, h - 16, h, key(k)) for name in ("shot", "step", "give")])
        return np.c_[
            emission * np.exp(-d[:, None] / 850),
            count("pair", h - 16, h, key(10 * k + v)),
            count("take", h - 16, h, key(v)),
        ]

    right = [cue(p, h) for h in (16, 32)]
    fake = [cue(wrong, h) for h in (16, 32)]

    def reaction(signals):
        return np.column_stack([*steps, *signals, signals[0] * steps[1][:, :1], signals[1] * steps[0][:, :1]])

    full = reaction(right)
    rotate = reaction(right[::-1])
    other = reaction(fake)
    core = make("full")

    def design(mode):
        response = {"wrong": other, "time": rotate}.get(mode, full)
        return np.c_[
            core,
            side * (mode != "base"),
            aligned * (mode not in ("base", "side")),
            response * (mode not in ("base", "side", "edge")),
        ].astype("f")

    a.update(edge=field.any((1, 2, 3)), donor=mates.any(1))
    return a, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = build(z)
    s = a["s"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "edge", "side", "wrong", "time"):
            if split != "strict" and mode in ("side", "wrong", "time"):
                continue
            x = design(mode)
            p = np.mean([fit(x, a["y"], tr[:, s], te[:, s], seed, True).sum(0) for seed in (921, 922)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
