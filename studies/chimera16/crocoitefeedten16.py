"""Forecast every remaining player's survival, including fights away
from the killer. The victim is already removed at the decision."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitefeednet16 import ROOT, degrees, development, events, fit, g, sample, torch

FILE = ROOT / "crocoitefeedten-live-local.npz"


def build(z):
    p = z["p"]
    x = z["x"][:, 4]
    prev = z["x"][:, 2]
    live = x[:, :, 5] > 0
    s = np.arange(len(p))
    keep = (z["remaining"] > 0) & live[s, p] & live[:, :5].any(1) & live[:, 5:].any(1)
    q, w = np.where(keep[:, None] & live)
    side = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    other = ~side
    allies = side & ~np.eye(10, dtype=bool)
    clock = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]
    count = events(z)
    end = np.minimum(96, np.minimum(z["remaining"], z["plant"] - z["t"] - 1))

    def outcome(k, limit=96):
        return count(k, 0, np.minimum(end, limit)[:, None], clock)[q, w] > 0

    y = np.c_[
        outcome("dead"), outcome("dead", 32), outcome("give"), outcome("take"), outcome("shot"), outcome("kill")
    ].astype("f")
    theta = degrees(x)
    old = degrees(prev)
    view = z["view"][:, 3]
    aim = np.exp(-theta / 10) * (x[:, :, 14, None] <= 0)
    gap = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    close = np.exp(-gap / 600) * live[:, None, :]
    agg = []
    for mask in (side, other):
        for v in (live, x[:, :, 5], x[:, :, 7]):
            agg.append((mask * v[:, None, :]).sum(2)[q, w])
        agg.append((close * mask * ~np.eye(10, dtype=bool)).max(2)[q, w])

    def summary(a):
        return np.c_[a.max(2)[q, w], a.max(1)[q, w], a.sum(2)[q, w], a.sum(1)[q, w]]

    core = np.c_[
        w < 5,
        x[q, w, 5:8],
        x[q, w, 8].clip(0, 30),
        x[q, w, 9:12],
        x[q, w, 14] > 0,
        np.linalg.norm(x[q, w, :3] - prev[q, w, :3], axis=1),
        np.column_stack(agg),
        summary(view),
        summary(view * aim),
        summary(view * close),
        summary(z["veil"][:, 3]),
        summary(view * np.exp(-old / 10)),
        summary(np.einsum("ij,bjk->bik", allies.astype(float), view * aim) * view),
    ]
    cues = np.column_stack(
        [count(k, h - 16, h, clock)[q, w] for k in ("give", "take", "shot", "step") for h in (-16, 0)]
    )

    def roles(v):
        return np.c_[
            w == v[q],
            w // 5 == v[q] // 5,
            close[q, w, v[q]],
            theta[q, w, v[q]],
            theta[q, v[q], w],
            view[q, w, v[q]],
            view[q, v[q], w],
            x[q, v[q], 5],
            x[q, v[q], 7],
            x[q, v[q], 14] > 0,
        ]

    role = roles(p)
    fake = roles(rotate(live)[s, p])

    def motion(m):
        paths = z["moves"][:, 3, :, :, m, :]
        return np.column_stack([summary(paths[:, :, :, k] * v) for k in range(3) for v in (aim, close)])

    path = motion(0)
    rev = motion(1)

    def design(mode):
        return np.c_[
            core,
            cues * (mode != "mute"),
            (fake if mode == "wrong" else role) * (mode != "plain"),
            (rev if mode == "reverse" else path) * (mode not in ("plain", "static", "wrong")),
        ].astype("f")

    return dict(q=q, w=w, y=y, live=live, p=p), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    q = a["q"]
    print(len(q), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "static", "plain", "wrong", "direct", "reverse", "mute"):
            if split != "strict" and mode in ("wrong", "reverse", "mute"):
                continue
            y = a["y"][:, :1] if mode == "direct" else a["y"]
            a[split + "_" + mode] = fit(make(mode), y, tr[:, q], te[:, q], 274, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
