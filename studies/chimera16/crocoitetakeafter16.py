"""New forecast clock at first observed reopening +48 or +64.
Whose aim is already aligned, who actually moved and who takes damage?
Selection is descriptive. All subsequent outcomes start strictly later."""

import numpy as np
from crocoitecontestscore16 import OUT
from crocoitetakeaim16 import ROOT, at, degrees, development, events, fit, g, sample, torch
from crocoitetakenet16 import FILE as BANK

FILE = ROOT / "crocoitetakeafter-duel-local.npz"
NAMES = ["give", "take", "dead", "kill", "clean", "loss", "first", "both", "reply", "friend", "trade", "traded", "win"]


def data(z, d):
    with np.load(BANK) as f:
        sel = np.flatnonzero(f["time"] < 999)
        s, w, p, v, h, y, vacant = [f[k][sel] for k in ("s", "w", "p", "v", "time", "y", "vacant")]
    x = z["x"][s, np.searchsorted(z["off"], h)]
    old = at(z, 32)[s]
    idx = np.arange(len(s))
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    assert (end >= h).all()
    count = events(z)

    def key(a):
        return (100 * z["r"][s].astype(np.int64) + a) * 10**7 + z["t"][s]

    def later(name, a):
        return count(name, h, end, key(a)) > 0

    give = later("pair", 10 * w + p)
    take = later("pair", 10 * p + w)
    np.testing.assert_array_equal(give, y[:, 16])
    np.testing.assert_array_equal(take, y[:, 17])
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, i, j, gun, kind, _ = f["events"].T

    def lag(mask, k, keys):
        log = (100 * r[mask].astype(np.int64) + k[mask]) * 10**7 + t[mask]
        log = np.r_[np.sort(log), 10**18]
        diff = log[np.searchsorted(log, keys + h[:, None], "right")] - keys
        return np.where(diff <= end[:, None], diff, 999)

    # Firearm damage order from the same pair log as the base labels.
    from crocoiteflashten16 import k

    log = np.r_[k.events()["pair"], 10**18]

    def damage(a, b):
        key0 = key(10 * a + b)
        lag0 = log[np.searchsorted(log, key0 + h, "right")] - key0
        return np.where(lag0 <= end, lag0, 999)

    dealt = damage(w, p)
    taken = damage(p, w)
    np.testing.assert_array_equal(dealt < 999, give)
    np.testing.assert_array_equal(taken < 999, take)
    kill = (kind == 1) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    when = lag(kill, j, clock)
    pairs = lag(
        kill,
        10 * i + j,
        (100 * z["r"][s, None].astype(np.int64) + 10 * np.arange(10) + p[:, None]) * 10**7 + z["t"][s, None],
    )
    ally = (np.arange(10) // 5 == w[:, None] // 5) & (np.arange(10) != w[:, None])
    by_enemy = lag(
        kill,
        10 * i + j,
        (100 * z["r"][s, None].astype(np.int64) + 10 * p[:, None] + np.arange(10)) * 10**7 + z["t"][s, None],
    )
    death = when[idx, p]
    friend = (ally & (pairs < 999)).any(1)
    trade = (pairs[idx, w] < 999) & (ally & (by_enemy < death[:, None])).any(1)
    traded = friend & (by_enemy[idx, w] < death)
    labels = np.c_[
        give,
        take,
        later("dead", w),
        later("kill", w),
        give & ~take,
        take & ~give,
        dealt < taken,
        give & take,
        later("shot", w),
        friend,
        trade,
        traded,
        d.win.to_numpy()[z["r"][s]] == (w < 5),
    ].astype("f")
    angle = degrees(x)
    prev = x.copy()
    prev[:, :, 3:5] = old[:, :, 3:5]
    before = degrees(prev)

    def person(a, b):
        shift = x[idx, a, :3] - old[idx, a, :3]
        return np.c_[
            x[idx, a, 5:9],
            x[idx, a, 11],
            x[idx, a, 14] > 0,
            np.linalg.norm(shift, axis=1),
            count("give", 32, h, key(a)),
            count("take", 32, h, key(a)),
        ]

    def sight(a, b):
        deg = angle[idx, a, b]
        return np.c_[deg, np.exp(-deg / 7), deg < 5, deg < 15]

    def cues(a, b):
        return np.c_[
            before[idx, a, b] - angle[idx, a, b], count("shot", h - 16, h, key(a)), count("step", h - 16, h, key(a))
        ]

    core = np.c_[
        h,
        w == v,
        w < 5,
        vacant,
        np.linalg.norm(x[idx, w, :3] - x[idx, p, :3], axis=1),
        person(w, p),
        person(p, w),
        (x[:, :5, 5] > 0).sum(1),
        (x[:, 5:, 5] > 0).sum(1),
    ]
    origin = np.c_[y[:, 3:5], y[:, 14:16], y[:, 18]]

    def design(mode):
        one = sight(w, p)
        two = sight(p, w)
        return np.c_[
            core,
            one * (mode not in ("blind", "noown")),
            two * (mode not in ("blind", "noenemy")),
            origin * (mode != "plain"),
            cues(w, p) * (mode != "mute"),
            cues(p, w) * (mode != "mute"),
        ].astype("f")

    return dict(
        s=s,
        w=w,
        p=p,
        v=v,
        h=h,
        y=labels,
        origin=origin,
        ready=np.c_[x[idx, w, 14] <= 0, x[idx, p, 14] <= 0],
        aligned=np.c_[angle[idx, w, p], angle[idx, p, w]],
    ), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z, d)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "blind", "plain", "mute", "noown", "noenemy"):
            if split != "strict" and mode in ("mute", "noown", "noenemy"):
                continue
            x = design(mode)
            y = a["y"]
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (123, 124)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
