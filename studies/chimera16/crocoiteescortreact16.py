"""At 32 ticks after Feed, compare changes in course against the
pre-feed approach to the same release proxy. Keep a fixed deadline."""

import numpy as np
from crocoiteescortfetch16 import FILE as BASE
from crocoiteescortfetch16 import ROUTE, degrees, events, forward, rotate
from crocoiteescortrace16 import ROOT, development, fit, g, sample, torch

FILE = ROOT / "crocoiteescortreact-change-local.npz"


def data(z):
    with np.load(BASE) as f, np.load(ROUTE) as geo:
        u = f["u"]
        keep = (f["wait"] > 32) & (z["remaining"][u] > 32) & (z["plant"][u] > z["t"][u] + 32)
        live = z["x"][u, 8, :, 5] > 0
        keep &= live[:, :5].any(1) & live[:, 5:].any(1)
        b = {k: f[k][keep] for k in ("u", "q", "age", "lethal", "wait", "who")}
        point = geo["point"][keep]
        route = geo["route"][keep, 4]
    u = b["u"]
    assert z["off"][8] == 32 and z["hs"][7] == 32
    seq = z["x"][u]
    x = seq[:, 8]
    n = len(u)
    live = x[:, :, 5] > 0
    b["y"] = np.where(b["wait"] <= 320, b["who"], 5)
    b["many"] = live[:, :5].sum(1) > 1
    picked = b["y"] < 5
    assert live[np.flatnonzero(picked), b["y"][picked]].all()
    r, w = np.where(live[:, :5])
    perm = rotate(live)[r, w]
    tick = z["t"][u]
    clock = (100 * z["r"][u, None].astype(np.int64) + np.arange(10)) * 10**7 + tick[:, None]
    count = events(z)
    dist = np.linalg.norm(point[:, None] - x[:, :, :3], axis=2)
    view = z["view"][u, 7]
    aim = np.exp(-degrees(x) / 12) * (x[:, :, 14, None] <= 0)
    incoming = (view * aim).max(1)
    outgoing = (view * aim).max(2)

    def stat(v):
        others = live[r, :5] & (np.arange(5) != w[:, None])
        friend = np.where(others, v[r, :5], 1e5).min(1)
        enemy = np.where(live[:, 5:], v[:, 5:], 1e5).min(1)[r]
        gap = v[r, w]
        return np.c_[
            gap,
            np.exp(-gap / 500),
            np.exp(-gap / 100),
            np.exp(-friend / 500),
            np.exp(-enemy / 500),
            gap < friend,
            gap < enemy,
        ]

    fixed = np.c_[
        live[r, :5].sum(1),
        live[r, 5:].sum(1),
        np.log1p(b["age"][r]),
        b["lethal"][r],
        x[r, w, 5:8],
        x[r, w, 8].clip(0, 30),
        x[r, w, 9:12],
        x[r, w, 14] > 0,
        incoming[r, w],
        outgoing[r, w],
        stat(dist),
    ]

    def motion(lo, hi):
        start = seq[:, lo, :, :3]
        end = seq[:, hi, :, :3]
        delta = end - start
        vec = point[:, None] - end
        norm = np.linalg.norm(vec, axis=2).clip(1)
        align = (forward(seq[:, hi, :, 3:5].reshape(-1, 2)).reshape(n, 10, 3) * vec).sum(2) / norm
        return np.stack(
            [
                np.linalg.norm(delta, axis=2),
                (delta * vec).sum(2) / norm,
                np.linalg.norm(point[:, None] - start, axis=2) - norm,
                align,
            ],
            2,
        )

    pre = motion(0, 4)
    after = motion(4, 8)
    final = motion(6, 8)
    signals = np.stack([count(key, h - 16, h, clock) for h in (16, 32) for key in ("step", "shot", "give", "take")], 2)
    zone = np.exp(-dist / 700) * live
    zone[:, 0:5] = 0
    streams = np.c_[signals[r, w], (zone[:, None] @ signals)[r, 0]]

    def make(mode):
        current = after[r, perm if mode == "swap" else w]
        use = mode not in ("static", "pre", "nav")
        travel = current.copy()
        if mode == "speed":
            travel[:, 1:] = 0
        v = np.c_[
            fixed,
            stat(route) * (mode == "nav"),
            pre[r, w] * (mode not in ("static", "post", "speed")),
            travel * use,
            final[r, w] * (mode in ("recent", "cue")),
            streams * (mode == "cue"),
        ]
        out = np.zeros((n, 5, v.shape[1]), "f")
        out[r, w] = v
        return out

    return b, live[:, :5], make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, live, make = data(z)
    u = b["u"]
    print(len(u), (b["age"] == 0).sum(), (b["y"] < 5).sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("static", "pre", "post", "both", "swap", "speed", "recent", "cue", "nav"):
            if split != "strict" and mode in ("speed", "nav", "cue"):
                continue
            b[split + "_" + mode] = fit(make(mode), live, b["y"], tr[:, u], te[:, u], 652)
        print(split, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
