"""Opening response for each survivor. Use state through half a second.
No observed later site, death, horizon validity or movement as features."""

import numpy as np
from crocoitecoralcue16 import contacts, degrees, events, g, rotate, torch
from crocoitefeedten16 import fit
from crocoitemarblegrid16 import FILE as GRID
from crocoitemarblegrid16 import OUT, ROOT, ROUTE, development, sample
from crocoitepreaimphys16 import forward

FILE = ROOT / "crocoitemarblenet-local.npz"
NAMES = ["two", "three", "five", "cross", "dead", "shot", "kill", "reply", "win"]


def outcomes(z, d, b, q, w):
    s = b["s"][q]
    t = z["t"][s]
    base = 100 * z["r"][s].astype(np.int64)
    clock = (base + w) * 10**7 + t
    count = events(z)
    stop = np.minimum(320, z["remaining"][s])

    def pulse(k):
        return count(k, 32, stop, clock) > 0

    with np.load(OUT / "popfire-local.npz") as f:
        r, tick, src, dst, gun, kind, _ = f["events"].T
        legal = (kind == 1) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        keys = np.sort((100 * r[legal].astype(np.int64) + src[legal] * 10 + dst[legal]) * 10**7 + tick[legal])
        ref = (base + 10 * w + z["p"][s]) * 10**7 + t
        lag = np.r_[keys, 10**18][np.searchsorted(keys, ref + 32, "right")] - ref
    y = np.c_[
        b["move"][q, :, w],
        b["flip"][q, 2, w],
        pulse("dead"),
        pulse("shot"),
        pulse("kill"),
        lag <= np.minimum(stop, 160),
        d.win.to_numpy()[z["r"][s]] == (w < 5),
    ]
    return y.astype("f")


def build(z, d, b, f):
    s = b["s"]
    live = b["live"]
    q, w = np.where(live)
    y = outcomes(z, d, b, q, w)
    idx = b["ix"]
    np.testing.assert_array_equal(s, f["s"][idx])
    held = f["held"][idx, :, 0]
    t = f["age"][idx]
    x = z["x"][s, 8]
    xy = x[:, :, :3]
    gap = np.linalg.norm(xy[:, :, None] - xy[:, None, :], axis=3)
    slot = np.arange(10)
    same = slot // 5 == w[:, None] // 5
    ally = same & live[q] & (slot != w[:, None])
    rival = ~same & live[q]
    p = z["p"][s]
    pose = x[q, w]
    dist = b["dist"]
    rank = dist[q, 3, w].argmin(1)

    def pool(mat):
        out = []
        for mask in (ally, rival):
            a = mat * mask[:, :, None]
            out.extend([a.sum(1), a.max(1)])
        return np.column_stack(out)

    def site(v):
        near = np.take_along_axis(v[q], rank[:, None, None], axis=2)[..., 0]
        return np.stack([near, v[q].sum(2) - near], 2)

    route = site(dist[:, 3])
    strength = np.exp(-route / 850)
    close = np.exp(-gap[q, w] / 700)
    board = np.c_[
        t[q],
        w < 5,
        p[q] == w,
        p[q] < 5,
        held[q, w],
        held[q].any(1),
        pose[:, 5:8],
        pose[:, 8].clip(0, 30),
        pose[:, 9:12],
        route[np.arange(len(w)), w],
        strength[np.arange(len(w)), w],
        close[np.arange(len(w)), p[q]],
        strength[np.arange(len(w)), p[q]],
        pool(np.concatenate([strength, close[:, :, None], held[q, :, None] * strength], 2)),
    ]
    run = []
    for i, j in [(1, 4), (2, 6)]:
        old = z["x"][s, j]
        delta = xy - old[:, :, :3]
        sign = site(dist[:, i] - dist[:, 3]).clip(-160, 160)
        run.extend(
            [
                sign[np.arange(len(w)), w],
                np.linalg.norm(delta[q, w], axis=1),
                pool(sign * strength),
                (forward(old[q, w, 3:5]) * forward(pose[:, 3:5])).sum(1),
            ]
        )
    speed = np.column_stack(run)
    perm = rotate(live)
    shift = perm[q, w]
    lookup = np.zeros_like(live, int)
    lookup[q, w] = np.arange(len(w))
    cues = contacts(z, b)

    def evidence(j):
        x = z["x"][s, j]
        sight = z["view"][s, j - 1]
        aim = np.exp(-degrees(x) / 12) * sight * (x[:, :, 14, None] <= 0)
        return np.concatenate(
            [cues[(j - 4) // 2], np.stack([aim.max(2), aim.max(1), sight.any(1), z["veil"][s, j - 1].any(2)], 2)], 2
        )

    a, c, e = map(evidence, (4, 6, 8))

    def design(mode):
        mot = speed.copy()
        if mode == "still":
            mot *= 0
        if mode == "wrongmove":
            mot = speed[lookup[q, shift]]
        h = np.maximum(a, c)
        end = e
        if mode == "stale":
            end = h
        if mode == "current":
            h = e
        v = np.concatenate([h, end], 2)
        if mode == "silent":
            v[:, :, [1, 2, 11, 12]] = 0
        if mode == "blind":
            v[:, :, [0, 6, 7, 8, 9, 10, 16, 17, 18, 19]] = 0
        if mode == "none":
            v *= 0
        if mode == "wrong":
            v = v[np.arange(len(v))[:, None], perm]
        own = v[q, w]
        local = v[q] * ally[:, :, None]
        help_ = np.c_[local.max(1), (local * close[:, :, None]).max(1), (local * strength[:, :, 1:2]).max(1)]
        if mode == "solo":
            help_ *= 0
        if mode == "relay":
            own *= 0
        return np.c_[board, mot, own, help_].astype("f")

    return dict(s=s, q=q, w=w, y=y, seen=e[q, w, 0], near=route[np.arange(len(w)), w]), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(ROUTE) as f:
        out, design = build(z, d, b, f)
        s = out["s"][out["q"]]
        print(out["y"].sum(0), flush=True)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in (
                "full",
                "none",
                "still",
                "wrongmove",
                "wrong",
                "silent",
                "blind",
                "solo",
                "relay",
                "stale",
                "current",
            ):
                if split != "strict" and mode in ("relay", "stale", "current", "wrongmove"):
                    continue
                x = design(mode)
                assert np.isfinite(x).all()
                out[split + "_" + mode] = fit(x, out["y"], tr[:, s], te[:, s], 281, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
