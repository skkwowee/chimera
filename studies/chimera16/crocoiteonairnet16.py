"""Learn turn and return-fire probabilities for the two matched bearings.
Keep shooter identity explicit. No input beyond the first shot."""

import numpy as np
from crocoiteflashten16 import ROOT, fit, g, torch
from crocoiteonairpair16 import at, degrees, development, events, match, sample

FILE = ROOT / "crocoiteonairnet-pairs-local.npz"
NAMES = ["turn", "late", "align", "shot", "reply", "chain", "take", "dead"]


def prepare(z):
    pairs = match(z)
    a, u, i, c = [pairs[k] for k in ("a", "u", "i", "c")]
    v = np.r_[i, c]
    active = np.r_[np.ones(len(a)), np.zeros(len(a))]
    a = np.tile(a, 2)
    u = np.tile(u, 2)
    count = events(z)
    x = at(z, 0)
    old = at(z, -8)
    theta = degrees(x)
    angle = theta[a, u, v]

    def facing(h):
        t = x.copy()
        t[:, :, 3:5] = at(z, h)[:, :, 3:5]
        return degrees(t)[a, u, v]

    delta = x[a, v, :3] - x[a, u, :3]
    dist = np.linalg.norm(delta, axis=1)

    def player(j):
        p = x[a, j, :3] - old[a, j, :3]
        return np.c_[
            np.linalg.norm(p, axis=1),
            (p * delta).sum(1) / dist.clip(1),
            x[a, j, 5],
            x[a, j, 8].clip(0, 30),
            x[a, j, 14] > 0,
            count("step", -16, 0)[a, j],
        ]

    state = np.c_[u < 5, angle, dist, delta[:, 2], theta[a, v, u], z["veil"][a, 3, u, v]]
    motion = np.c_[facing(-8) - angle, facing(-16) - angle, facing(-32) - angle, player(u), player(v)]
    view = z["view"][:, 3]
    info = np.c_[
        view[a, u].sum(1), view[a, v].sum(1), view[a, :, v].sum(1), view[a, :, u].sum(1), count("take", -16, 0)[a, v]
    ]
    same = np.arange(10) // 5 == u[:, None] // 5
    team = np.c_[(same * count("take", -16, 0)[a]).sum(1), (same * count("shot", -16, 0)[a]).sum(1)]

    def make(mode):
        cue = active.copy()
        if mode in ("mute", "state"):
            cue *= 0
        if mode == "wrong":
            flip = np.random.default_rng(622).random(len(i)) < 0.5
            cue = np.where(np.tile(flip, 2), 1 - cue, cue)
        return np.c_[
            state,
            motion * (mode != "still"),
            info * (mode not in ("blind", "state")),
            team * (mode not in ("blind", "state")),
            cue,
        ].astype("f")

    end = np.minimum(z["remaining"][a], z["plant"][a] - z["t"][a] - 1)
    key = (100 * z["r"][a].astype(np.int64) + 10 * u + v) * 10**7 + z["t"][a]

    def hit(lo):
        return count("pair", lo, np.minimum(end, 128), key) > 0

    def turn(h):
        return (angle - facing(h) >= 12) & (end >= h) & (at(z, h)[a, u, 5] > 0)

    early = turn(16)
    late = turn(32)
    align = (facing(32) < 10) & (end >= 32) & (at(z, 32)[a, u, 5] > 0)
    own = (100 * z["r"][a].astype(np.int64) + u) * 10**7 + z["t"][a]

    def event(name, h):
        return count(name, 0, np.minimum(end, h), own) > 0

    y = np.c_[
        early, late, align, event("shot", 64), hit(0), early & hit(16), event("take", 128), event("dead", 128)
    ].astype("f")
    return pairs, y, make


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    pairs, y, make = prepare(z)
    print(len(y), y.sum(0), flush=True)
    s = np.tile(pairs["a"], 2)
    out = dict(pairs, y=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "mute", "wrong", "still", "blind", "state", "direct"):
            x = make(mode)
            label = y[:, :1] if mode == "direct" else y
            p = np.mean([fit(x, label, tr[:, s], te[:, s], seed).sum(0) for seed in (651, 652, 653)], 0)
            out[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
