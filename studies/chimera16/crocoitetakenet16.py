"""Every living teammate and original player facing the same opponent.
Keep blocked observers at the forecast. Model the first sampled opening,
including the possibility someone dies before any opening is observed."""

import numpy as np
from crocoitebreakland16 import returns
from crocoitebreaknet16 import ROOT, fit, g, torch
from crocoitetakeray16 import FILE as RAY
from crocoitetakeray16 import at, degrees, development, events, sample

FILE = ROOT / "crocoitetakenet-player-local.npz"
NAMES = [
    "line48",
    "line64",
    "either",
    "own",
    "other",
    "aim",
    "threat",
    "give",
    "take",
    "dead",
    "kill",
    "shot",
    "traded",
    "trade",
    "first",
    "solo",
    "convert",
    "punished",
    "partner",
]


def prepare(z):
    with np.load(RAY) as f:
        shots, enemy, actor, ix, slot = [f[k] for k in ("s", "p", "v", "q", "w")]
        seen = z["view"][shots[ix], 7, slot, enemy[ix]]
        rows = np.flatnonzero(~seen)
        q, w = ix[rows], slot[rows]
        s, p, v = shots[q], enemy[q], actor[q]
        future = f["future"]
        after = future[rows]
        moves = f["moves"][rows].reshape(len(q), 5, 15)
        peer = f["peers"][q, w] & f["peers"][q, p]
    anchor = w == v
    own_now = z["view"][shots, 7, actor, enemy]
    all_open = np.bincount(ix, weights=seen, minlength=len(shots))
    vacant = all_open[q] == 0
    now = own_now[q]
    first_time = np.where(future[:, 0, 2], 48, np.where(future[:, 1, 2], 64, 999))
    time = first_time[rows]
    earliest = np.full(len(shots), 999)
    np.minimum.at(earliest, q, time)
    first = (time == earliest[q]) & (time < 999) & vacant
    solo = first & (np.bincount(q, weights=first, minlength=len(shots))[q] == 1)
    k = np.where(time == 48, 0, 1)
    idx = np.arange(len(s))
    alive, orig, line, fixed, own, other, aim, threat = after[idx, k].T
    opened = time < 999
    tag = opened & fixed & own & ~other
    reverse = opened & fixed & ~own & other
    count = events(z)
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))

    def key(a):
        return (100 * z["r"][s].astype(np.int64) + a) * 10**7 + z["t"][s]

    def later(name, a, lo=32):
        return count(name, lo, end, key(a)) > 0

    trade = returns(z, s, w, p)
    y = np.c_[
        after[:, :, 2],
        opened,
        tag,
        reverse,
        after[:, :, 6].any(1),
        after[:, :, 7].any(1),
        later("pair", 10 * w + p),
        later("pair", 10 * p + w),
        later("dead", w),
        later("kill", w),
        later("shot", w),
        trade[:, :2],
        first,
        solo,
        opened & later("pair", 10 * w + p, np.minimum(time, end)),
        opened & later("pair", 10 * p + w, np.minimum(time, end)),
        solo & ~anchor & orig,
    ].astype("f")
    x = at(z, 32)[s]
    prev = at(z, 24)[s]
    ang = degrees(x)
    old = degrees(prev)
    view = z["view"][s, 7]
    active = x[:, :, 5] > 0
    aim = view * np.exp(-ang / 10) * (x[:, :, 14, None] <= 0)

    def base(a, b):
        team = (np.arange(10) // 5 == a[:, None] // 5) & active
        return np.c_[
            x[idx, a, 5:9],
            x[idx, a, 11],
            x[idx, a, 14] > 0,
            ang[idx, a, b],
            np.exp(-ang[idx, a, b] / 15),
            view[idx, a, b],
            z["veil"][s, 7, a, b],
            team.sum(1),
            aim[idx, a].max(1),
            aim[idx, :, a].max(1),
        ]

    def gap(a, b):
        return np.linalg.norm(x[idx, a, :3] - x[idx, b, :3], axis=1)

    def pace(a, b):
        shift = x[idx, a, :3] - prev[idx, a, :3]
        direction = x[idx, b, :3] - x[idx, a, :3]
        return np.c_[
            np.linalg.norm(shift, axis=1),
            (shift * direction).sum(1) / gap(a, b).clip(1),
            old[idx, a, b] - ang[idx, a, b],
            z["view"][s, 4:7, a, b],
        ]

    def cue(names, who):
        return np.column_stack([count(name, lo, lo + 16, key(a)) for name in names for a in who for lo in (0, 16)])

    core = np.c_[
        anchor,
        w < 5,
        w == z["i"][s],
        gap(w, p),
        base(w, p),
        base(p, w),
        pace(w, p),
        pace(p, w),
        cue(["take", "give"], [w, p]),
    ]
    audio = cue(["step", "shot"], [w, p])
    team = np.c_[
        now,
        v == z["i"][s],
        gap(w, v),
        gap(v, p),
        base(v, p),
        pace(v, p),
        cue(["take", "give", "shot", "step"], [v]),
        all_open[q],
    ]

    def design(mode):
        m = {"reverse": 1, "peer": 2, "enemy": 3, "lag": 4}.get(mode, 0)
        return np.c_[core, audio * (mode != "mute"), team * (mode != "alone"), moves[:, m] * (mode != "none")].astype(
            "f"
        )

    return dict(s=s, q=q, w=w, p=p, v=v, vacant=vacant, now=now, peer=peer, time=time, y=y), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = prepare(z)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "reverse", "peer", "enemy", "lag", "mute", "alone", "direct"):
            if split != "strict" and mode in ("reverse", "mute", "alone", "direct"):
                continue
            x = design(mode)
            y = a["y"] if mode != "direct" else a["y"][:, 2:3]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (481, 482)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
