"""Prospective responses to a shooter with one opposing holder at onset.
All other teammates, even behind geometry, can reply. No later survival filter."""

import numpy as np
from crocoiteonairpair16 import OUT, at, degrees, events, k
from crocoitereliefprior16 import ROOT, development, fit, g, sample, torch

FILE = ROOT / "crocoitereliefearly-reply-local.npz"
NAMES = ["hit", "kill", "trade", "dead", "loss", "quick"]


def build(z):
    count = events(z)
    x = at(z, 0)
    idx = np.arange(len(x))
    src = z["i"]
    lock = z["view"][idx, 3, :, src] & (x[:, :, 14] <= 0) & (degrees(x)[idx, :, src] <= 15)
    holder = lock.argmax(1)
    pool = (lock.sum(1) == 1)[:, None] & (np.arange(10) // 5 == holder[:, None] // 5) & ~lock
    end = np.minimum(128, np.minimum(z["remaining"], z["plant"] - z["t"] - 1))
    with np.load(OUT / "popfire-local.npz") as f:
        rr, tm, sh, vic, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (gun == 1) & (sh >= 0) & (vic >= 0) & (sh // 5 != vic // 5)
    kills = np.sort((100 * rr[valid].astype(np.int64) + 10 * sh[valid] + vic[valid]) * 10**7 + tm[valid])
    hits = k.events()["pair"]

    def when(keys, key):
        return np.r_[keys, 10**18][np.searchsorted(keys, key)] - key

    out = []

    def frame(h):
        a = at(z, h)
        r, v = np.where(pool & (a[:, :, 5] > 0) & (a[idx, src, 5] > 0)[:, None] & (end >= h)[:, None])
        u = holder[r]
        i = src[r]
        start = z["t"][r]
        base = 100 * z["r"][r].astype(np.int64)

        def pair(p, q):
            return (base + 10 * p + q) * 10**7 + start

        def actor(p):
            return (base + p) * 10**7 + start

        dmg = when(hits, pair(v, i) + h + 1) + 1
        kill = when(kills, pair(v, i) + h + 1) + 1
        fall = when(kills, pair(i, u))
        down = (fall <= h) & (a[r, u, 5] <= 0)
        paid = kill <= end[r] - h
        y = np.c_[
            dmg <= end[r] - h,
            paid,
            paid & (fall < kill + h),
            count("dead", h, end[r], actor(v)) > 0,
            (fall > h) & (fall <= end[r]),
            dmg <= np.minimum(16, end[r] - h),
        ].astype("f")
        seen = z["view"][:, np.searchsorted(z["hs"], h)]
        angle = degrees(a)

        def dist(p, q):
            return np.linalg.norm(a[r, p, :3] - a[r, q, :3], axis=1)

        def sight(p, q):
            return np.c_[
                seen[r, p, q],
                angle[r, p, q],
                np.exp(-angle[r, p, q] / 10),
                seen[r, p, q] * np.exp(-angle[r, p, q] / 10),
                z["veil"][r, np.searchsorted(z["hs"], h), p, q],
            ]

        core = np.c_[
            v < 5,
            np.full(len(r), h),
            down,
            a[r, u, 5],
            a[r, v, 5:9],
            a[r, i, 5:9],
            a[r, v, 14] > 0,
            a[r, i, 14] > 0,
            dist(v, i),
            np.linalg.norm(a[r, v, :3] - x[r, u, :3], axis=1),
            seen[r, v].sum(1),
            seen[r, :, i].sum(1),
        ]
        look = np.c_[sight(v, i), sight(i, v)]
        cues = np.column_stack(
            [count(name, h - 16, h, actor(p)) for name in ("shot", "step", "take", "give") for p in (v, i, u)]
        )
        old = at(z, h - 8)
        prev = degrees(old)
        move = np.c_[
            np.linalg.norm(a[r, v, :3] - old[r, v, :3], axis=1),
            np.linalg.norm(a[r, i, :3] - old[r, i, :3], axis=1),
            prev[r, v, i] - angle[r, v, i],
            prev[r, i, v] - angle[r, i, v],
            z["view"][r, np.searchsorted(z["hs"], h - 8), v, i],
        ]
        out.append(
            dict(
                r=r,
                v=v,
                u=u,
                i=i,
                h=np.full(len(r), h),
                y=y,
                down=down,
                dmg=dmg,
                kill=kill,
                core=core,
                look=look,
                cues=cues,
                move=move,
                prior=count("pair", -1, h, pair(v, i)) > 0,
            )
        )

    for h in (0, 8, 16, 24, 32):
        frame(h)
    return {key: np.concatenate([o[key] for o in out]) for key in out[0]}


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = build(z)
    core, look, cues, move = [a.pop(k) for k in ("core", "look", "cues", "move")]
    r = a["r"]
    _, j, b, n = np.unique(r * 64 + a["h"], return_index=True, return_inverse=True, return_counts=True)
    peer = j[b] + (np.arange(len(r)) - j[b] + 1) % n[b]
    assert (r[peer] == r).all()
    print(len(r), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "current", "mute", "peer", "base", "direct"):
            if split != "strict" and mode in ("base", "direct"):
                continue
            extra = np.c_[
                look * (mode != "base"), cues * (mode not in ("mute", "base")), move * (mode not in ("current", "base"))
            ]
            x = np.c_[core, extra[peer] if mode == "peer" else extra].astype("f")
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            p = np.mean([fit(x, y, tr[:, r], te[:, r], seed, True).sum(0) for seed in (701, 702)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
