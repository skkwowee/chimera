"""Forecast real and frozen-target openings by initially screened allies.
Keep the opportunity set frozen at decision time. A plant, round end or
death before a checkpoint precludes an observed opening there."""

import numpy as np
from crocoiteclearancefuture16 import FILE as FUTURE
from crocoiteclearanceray16 import FILE as HULL
from crocoiteclearanceray16 import LINES
from crocoiteonairpair16 import degrees, events
from crocoitereliefprior16 import fit
from crocoitetrionet16 import ROOT, development, g, read, sample, torch

FILE = ROOT / "crocoiteclearanceopen-lines-local.npz"
NAMES = ["open16", "open32", "self16", "self32", "other32", "usable32", "hit", "trade", "dead", "fire"]


def build(z):
    a = read()
    s, h, u, i = [a[k] for k in ("s", "h", "u", "i")]
    x = z["x"][s, np.searchsorted(z["off"], h)]
    old = z["x"][s, np.searchsorted(z["off"], h - 8)]
    idx = np.arange(len(s))
    slot = np.arange(10)
    view = z["view"][s, np.searchsorted(z["hs"], h)]
    blocked = (x[:, :, 5] > 0) & (slot // 5 == u[:, None] // 5) & (slot != u[:, None]) & ~view[idx, :, i]
    r, p = np.where(blocked)
    v = i[r]
    w = u[r]
    shot = s[r]
    t = h[r]
    base = 100 * z["r"][shot].astype(np.int64)
    clock = z["t"][shot].astype(np.int64)
    count = events(z)

    def actor(k):
        return (base + k) * 10**7 + clock

    end = np.minimum(128, np.minimum(z["remaining"][shot], z["plant"][shot] - clock - 1))

    def outcomes():
        with np.load(FUTURE) as f:
            np.testing.assert_array_equal(s, f["s"])
            yy = f["out16"][r, p, v]
            late = f["out32"][r, p, v]
            ok = f["ok32"][r, p, v]
        exact = np.isin(a["path"][r], [4, 6]) & (a["killer"][r] == v) & (a["back"][r] == p)
        hit = count("pair", t, end, (base + 10 * p + v) * 10**7 + clock) > 0
        return np.c_[
            yy[:, 0],
            late[:, 0],
            yy[:, 1],
            late[:, 1],
            late[:, 2],
            late[:, 3],
            hit,
            exact,
            count("dead", t, end, actor(p)) > 0,
            count("shot", t, np.minimum(t + 32, end), actor(p)) > 0,
        ].astype("f"), ok

    y, ok = outcomes()
    with np.load(LINES) as f, np.load(HULL) as b:
        lines = [f["out"], b["body"], b["ground"]]
        friend = lines[0][r, p, w, 0]

    def gap(a, b):
        return np.linalg.norm(a - b, axis=1)

    angle = degrees(x)
    prev = degrees(old)

    def link(j, k):
        dist = gap(x[r, j, :3], x[r, k, :3])
        return np.c_[
            np.exp(-dist / 500),
            np.exp(-dist / 1500),
            np.exp(-angle[r, j, k] / 30),
            np.exp(-angle[r, j, k] / 10),
            view[r, j, k],
        ]

    core = np.c_[
        p < 5,
        t,
        x[r, p, 5:8],
        x[r, v, 5:8],
        x[r, w, 5:8],
        x[r, p, 14] > 0,
        x[r, v, 14] > 0,
        friend,
        link(p, v),
        link(v, p),
        link(w, v),
        link(v, w),
        link(p, w),
        z["veil"][shot, np.searchsorted(z["hs"], t), p, v],
    ]
    move = np.column_stack(
        [gap(x[r, k, :3], old[r, k, :3]) for k in (p, v, w)]
        + [prev[r, p, v] - angle[r, p, v], prev[r, v, p] - angle[r, v, p]]
    )

    def cues(names):
        return np.column_stack([count(k, t - 16, t, actor(j)) for k in names for j in (p, v, w)])

    noise = cues(("shot", "step"))
    damage = cues(("take", "give"))

    def test(line, j, k):
        ray = line[r, j, k]
        return np.c_[ray[:, 1:3].any(1), ray[:, 3:5].any(1), ray[:, 5], ray[:, 6]]

    sims = [np.c_[test(line, p, v), test(line, v, p)] for line in lines]
    _, j, b, n = np.unique(r, return_index=True, return_inverse=True, return_counts=True)
    peer = j[b] + (np.arange(len(r)) - j[b] + 1) % n[b]

    def design(mode):
        geom = np.column_stack([sims[0], sims[2]])
        if mode == "none":
            geom *= False
        if mode == "simple":
            geom[:, 8:] = False
        if mode == "ground":
            geom[:, :8] = False
        if mode == "wrong":
            geom = geom[peer]
        if mode == "reverse":
            geom = geom[:, [0, 1, 3, 2, 4, 5, 7, 6, 8, 9, 11, 10, 12, 13, 15, 14]]
        return np.c_[core, move * (mode != "static"), noise * (mode != "mute"), damage, geom].astype("f")

    return dict(
        r=r, p=p, v=v, y=y, ok=ok, s=shot, h=t, choice=n[b] > 1, eye=sims[0], body=sims[1], ground=sims[2]
    ), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = build(z)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "simple", "ground", "wrong", "mute", "static", "reverse", "direct"):
            if split != "strict" and mode in ("static", "reverse", "direct", "ground"):
                continue
            x = design(mode)
            y = a["y"] if mode != "direct" else a["y"][:, 1:2]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (337, 338)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:2], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
