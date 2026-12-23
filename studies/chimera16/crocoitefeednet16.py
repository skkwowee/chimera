"""Predict the exact teammate returning a gun kill before feed +96.
Later snapshots are independent decisions with the original deadline."""

import numpy as np
from crocoitefeedray16 import FILE as RAY
from crocoitefeedray16 import development, read
from crocoiteflashten16 import k
from crocoitefrontten16 import ROOT, degrees, events, fit, g, torch

FILE = ROOT / "crocoitefeednet-returns-local.npz"
NAMES = ["reply", "quick", "give", "take", "dead", "shot", "first"]


def sample():
    z = read()
    with np.load(RAY) as f:
        for key in ("r", "t", "p", "w"):
            np.testing.assert_array_equal(z[key], f[key])
        for key in ("hs", "view", "veil", "moves"):
            z[key] = f[key]
    z["i"] = z["p"]
    return z


def build(z, h):
    s = np.arange(len(z["r"]))
    p = z["p"]
    x = z["x"][:, np.searchsorted(z["off"], h)]
    live = x[:, :, 5] > 0
    keep = (z["t"] + h < z["plant"]) & (z["remaining"] > h) & live[s, p]
    enemy = live & (np.arange(10) // 5 != p[:, None] // 5)
    q, w = np.where(keep[:, None] & enemy)
    target = p[q]
    victim = z["w"][q]
    base = z["r"][q].astype(np.int64) * 100
    clock = z["t"][q]
    stop = np.minimum(96, np.minimum(z["remaining"][q], z["plant"][q] - clock - 1))
    event = k.events()

    def when(log, key):
        a = np.r_[log, 10**18]
        ref = key * 10**7 + clock
        time = a[np.searchsorted(a, ref + h, "right")] - ref
        return np.where(time <= stop, time, 999)

    give = when(event["pair"], base + w * 10 + target)
    take = when(event["pair"], base + target * 10 + w)
    keys = (100 * z["r"].astype(np.int64) + z["w"]) * 10**7 + z["t"]
    order = np.argsort(keys)
    ref = (base + target) * 10**7 + clock
    idx = np.searchsorted(np.r_[keys[order], 10**18], ref + h, "right")
    lag = np.r_[keys[order], 10**18][idx] - ref
    reply = (lag <= stop) & (np.r_[p[order], -1][idx] == w)
    count = events(z)

    def pulse(name, offset, lo, hi):
        return count(name, lo, hi, (base + offset) * 10**7 + clock)

    dead = pulse("dead", w, h, stop) > 0
    shot = pulse("shot", w, h, stop) > 0
    y = np.c_[reply, reply & (lag <= h + 32), give < 999, take < 999, dead, shot, give < take].astype("f")
    assert np.bincount(q, weights=reply).max() <= 1
    a = dict(q=q, w=w, y=y, lag=np.where(reply, lag - h, 999), h=np.full_like(q, h))
    l = np.searchsorted(z["hs"], h)
    view = z["view"][:, l]
    a["seen"] = view[q, w, target]
    a["smoke"] = z["veil"][q, l, w, target]
    a["blind"] = x[q, w, 14] > 0
    slot = np.arange(10)
    alt = live[q] & (slot // 5 == target[:, None] // 5) & (slot != target[:, None])
    dist = np.linalg.norm(x[q, :, :3] - x[q, target, None, :3], axis=2)
    donor = np.where(alt.any(1), np.where(alt, dist, np.inf).argmin(1), target)
    a["alt"] = alt.any(1)

    def cues(src, lo):
        return np.column_stack([pulse(name, src, lo, lo + 16) for name in ("step", "shot", "give", "take")])

    noise = cues(target, h - 16)
    fake = cues(donor, h - 16)
    past = cues(target, h - 32)
    self_ = cues(w, h - 16)

    def pose(at):
        u = z["x"][:, np.searchsorted(z["off"], at)]
        ang = degrees(u)
        j = np.searchsorted(z["hs"], at)
        rays = z["view"][:, j]
        aim = rays * np.exp(-ang / 12) * (u[:, :, 14, None] <= 0)
        facing = ang[q, w, target]
        away = ang[q, target, w]
        du = np.linalg.norm(u[q, w, :3] - u[q, target, :3], axis=1)
        bundle = np.c_[
            du,
            np.exp(-du / 600),
            facing,
            np.exp(-facing / 10),
            away,
            np.exp(-away / 10),
            rays[q, w, target],
            rays[q, target, w],
            z["veil"][q, j, w, target],
            aim[q, w, target],
            aim[q, target, w],
            aim[q, :, target].sum(1),
            aim[q, target].sum(1),
            aim[q, :, w].sum(1),
            aim[q, w].sum(1),
        ]
        state = np.c_[
            u[q, w, 5:8],
            u[q, target, 5:8],
            u[q, w, 8].clip(0, 30),
            u[q, target, 8].clip(0, 30),
            u[q, w, 9:12],
            u[q, target, 9:12],
            u[q, w, 14] > 0,
            u[q, target, 14] > 0,
        ]
        return bundle, state

    now, state = pose(h)
    old, prev = pose(h - 16)
    near = np.linalg.norm(x[q, w, :3] - z["x"][q, 3, victim, :3], axis=1)
    role = np.c_[w < 5, live[q, :5].sum(1), live[q, 5:].sum(1), near]

    def make(mode):
        stale = mode == "stale"
        move = z["moves"][q, l, w, target, int(mode == "reverse")]
        sound = {"wrong": fake, "past": past}.get(mode, noise)
        return np.c_[
            role,
            prev if stale else state,
            old if stale else now,
            old,
            move * (mode not in ("static", "stale")),
            self_ * (not stale),
            sound * (mode != "mute" and not stale),
        ].astype("f")

    return a, make


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    bank = {}
    for h in (0, 16, 32):
        a, make = build(z, h)
        q = a["q"]
        print(h, len(q), a["y"].sum(0), flush=True)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "static", "reverse", "mute", "wrong", "past", "stale", "direct"):
                if split != "strict" and mode in ("past", "reverse", "wrong"):
                    continue
                x = make(mode)
                y = a["y"] if mode != "direct" else a["y"][:, :1]
                a[split + "_" + mode] = fit(x, y, tr[:, q], te[:, q], 431, True).sum(0)
            print(h, split, flush=True)
        bank.update({str(h) + "_" + k: v for k, v in a.items()})
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
