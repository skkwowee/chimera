"""Did a player turn toward a previously screened opponent's bearing?
Measure rotation only. Freeze both endpoints at the update, replace
the observer view angles with the later ones for labels only."""

import numpy as np
from crocoiteflashten16 import ROOT, board, degrees, development, fit, g, k, m, sample, torch

FILE = ROOT / "crocoitestrideturn-pair-local.npz"
NAMES = ["turn", "align", "fire", "give", "link", "take"]


def prepare(z):
    s, h, x, live, rays = board(z)
    slot = np.arange(10)
    foe = slot[:, None] // 5 != slot // 5
    line = rays[:, :, :, 0] & foe
    past = line.copy()
    for tick in (24, 32, 40, 48, 56, 64):
        ix = np.flatnonzero(h == tick)
        assert (s[ix] == s[ix - 1]).all()
        past[ix] |= past[ix - 1]
    angle = degrees(x)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    ok = foe & live[:, :, None] & live[:, None, :] & ~past & (dist < 1400) & (angle >= 20) & (angle <= 135)
    # No +72 pose exists, so skip the +56 prediction clock for every report.
    ok &= (h != 56)[:, None, None]
    q, u, v = np.where(ok)

    # Hold all coordinates fixed even when measuring prior rotation.
    def pose(dh):
        off = h + dh
        ix = np.searchsorted(z["off"], off)
        np.testing.assert_array_equal(z["off"][ix[q]], off[q])
        return z["x"][s, ix]

    def facing(a):
        frozen = x.copy()
        frozen[:, :, 3:5] = a[:, :, 3:5]
        return degrees(frozen)[q, u, v]

    old = pose(-8)
    earlier = pose(-16)
    theta = angle[q, u, v]

    def move(a, b):
        return np.linalg.norm(a[:, :, :3] - b[:, :, :3], axis=2)

    speed = move(x, old)
    speed0 = move(old, earlier)
    delta = x[q, v, :3] - x[q, u, :3]
    distance = dist[q, u, v]

    def radial(j):
        return ((x[q, j, :3] - old[q, j, :3]) * delta).sum(1) / distance.clip(1)

    now = 100 * z["r"][s].astype(np.int64)
    stamp = z["t"][s] + h
    clock = (now[:, None] + slot) * 10**7 + stamp[:, None]
    log = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, src, _, _, kind, _ = f["events"].T
    step = (kind == 3) & (src >= 0)
    log["step"] = np.sort((100 * rr[step].astype(np.int64) + src[step]) * 10**7 + t[step])

    def count(name, lo, hi, key=clock):
        times = log[name]
        return np.searchsorted(times, key + hi, "right") - np.searchsorted(times, key + lo, "right")

    shot = count("shot", -16, 0)
    step = count("step", -16, 0)
    take = count("take", -16, 0)
    ally = (slot // 5 == u[:, None] // 5) & (slot != u[:, None])
    cover = (line[q, :, v] & ally).sum(1)
    exposed = line.sum(2)
    sight = np.c_[
        rays[q, u, v, 1], x[q, u, 14] > 0, x[q, v, 14] > 0, exposed[q, u], exposed[q, v], cover, angle[q, v, u]
    ]
    drive = np.c_[speed[q, u], speed[q, v], speed0[q, v], radial(u), radial(v), move(x, earlier)[q, v]]
    context = np.c_[
        h[q],
        distance,
        delta[:, 2],
        theta,
        facing(old) - theta,
        facing(earlier) - theta,
        u < 5,
        x[q, u, 5],
        x[q, v, 5],
        x[q, u, 8].clip(0, 30),
        u == z["i"][s[q]],
        u == z["j"][s[q]],
        v == z["i"][s[q]],
        v == z["j"][s[q]],
        shot[q, u],
        step[q, u],
        take[q, u],
        sight,
    ]
    src, who = np.where(live)
    _, first, idx, n = np.unique(src * 2 + who // 5, return_index=True, return_inverse=True, return_counts=True)
    peer = first[idx] + (np.arange(len(src)) - first[idx] + 1) % n[idx]
    other = np.zeros_like(live, dtype=int)
    other[src, who] = who[peer]

    def cues(name, mode):
        j = other[q, v] if mode == "wrong" else v
        lag = -16 if mode == "stale" else 0
        col = np.column_stack([count(name, lag - 8, lag)[q, j], count(name, lag - 16, lag - 8)[q, j]])
        if mode == name or mode == "mute":
            col *= 0
        return col

    def make(mode):
        return np.c_[context, drive * (mode != "still"), cues("step", mode), cues("shot", mode)].astype("f")

    end = np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1) - h
    future = pose(16)
    diff = facing(future)
    valid = (end[q] >= 16) & (future[q, u, 5] > 0) & (count("dead", 0, 16)[q, u] == 0)
    turn = valid & (theta - diff >= 12)
    align = valid & (diff < 10)
    key = (now[q] + 10 * u + v) * 10**7 + stamp[q]

    def target(name, duration):
        return count(name, 0, np.minimum(end, duration)[:, None])[q, u] > 0

    link = count("pair", 0, np.minimum(end[q], 128), key) > 0
    y = np.c_[turn, align, target("shot", 32), target("give", 128), link, target("take", 128)].astype("f")
    flags = dict(
        q=q,
        u=u,
        v=v,
        s=s,
        h=h,
        y=y,
        quiet=shot[q, u] == 0,
        foot=step[q, v] > 0,
        gun=shot[q, v] > 0,
        angle=theta,
        range=distance,
        stationary=np.abs(facing(old) - theta) < 3,
    )
    return flags, make


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    a, make = prepare(z)
    s = a["s"][a["q"]]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "step", "shot", "mute", "stale", "wrong", "still", "direct"):
            if split != "strict" and mode in ("still", "direct"):
                continue
            x = make(mode)
            label = a["y"] if mode != "direct" else a["y"][:, :1]
            p = np.mean([fit(x, label, tr[:, s], te[:, s], seed).sum(0) for seed in (564, 565)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
