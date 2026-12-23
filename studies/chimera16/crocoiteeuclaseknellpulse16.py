"""Age-matched aim controls, helper isolation and player-specific firing rhythm."""

import numpy as np
from crocoiteeuclaseknellanswer16 import OUT, SPLITS, data, fit, prob, store, train


def pulse(v):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, g, _, _, kind, _ = f["events"].T
    good = (kind == 2) & (g >= 0) & (g < 10)
    keys = np.unique((r[good].astype(np.int64) * 100 + g[good]) * 10**7 + t[good])
    keys = np.r_[-(10**17), -(10**17), -(10**17), keys]

    def timing(actor, lag):
        q = (v["r"] * 100 + actor) * 10**7 + v["read"] - lag
        j = np.searchsorted(keys, q, "right") - 1
        age = q - keys[j]
        gap = keys[j] - keys[j - 1]
        old = keys[j - 1] - keys[j - 2]
        firing = (gap <= 16) & (gap >= 3) & (age <= gap + 2)
        return np.c_[
            np.exp(-age / 6),
            age <= 2,
            age <= 6,
            (age <= 16) & (gap <= 12),
            firing,
            firing & (gap - age <= 3),
            firing & (abs(old - gap) <= 1),
        ]

    def signals(lag):
        return np.c_[timing(v["g"], lag), timing(v["v"], lag)]

    return signals(0), signals(16)


def options(v):
    fire, stale = pulse(v)
    age = v["lag"]
    geo = v["geo"][:, :18]
    rot = v["rotate"][:, :18]
    a = np.c_[v["stock"], v["activity"]]
    clock = np.c_[age / 192, np.exp(-age / 16), age <= 8, age <= 32, age <= v["age"]]
    base = np.c_[a, clock]
    dist = geo[:, [0, 6, 12]]
    yield "act", a
    yield "age", base
    yield "range", np.c_[base, dist]
    yield "duel", np.c_[base, geo[:, :6], geo[:, 12:], dist[:, 1]]
    yield "watch", np.c_[base, geo]
    yield "other", np.c_[base, geo[:, :6], rot[:, 6:12], geo[:, 12:]]
    yield "victim", np.c_[base, rot[:, :6], geo[:, 6:]]
    yield "axis", np.c_[base, geo[:, [0, 1, 6, 7, 12, 13]]]
    yield "visible", np.c_[base, geo[:, [0, 1, 2, 6, 7, 8, 12, 13, 14]]]
    yield "fresh", np.c_[base, geo * (age <= 32)[:, None]]
    yield "dim", np.c_[base, geo * np.exp(-age[:, None] / 24)]
    yield "pulse", np.c_[base, geo, fire]
    yield "stale", np.c_[base, geo, stale]
    yield "rhythm", np.c_[base, fire]
    yield "lean", np.c_[v["stock"], clock, geo, fire]


def main():
    b, d, v = data()
    y = np.c_[v["roles"], v["tempo"], v["targets"]]
    out = {}
    for split in SPLITS:
        tr, te = train(b, v, split)
        for name, x in options(v):
            for penalty in (100, 250, 700, 1800) if name in ("act", "age", "watch", "pulse", "lean") else (250,):
                q = (np.c_[np.ones(len(x)), x][:, :, None] * fit(x, y, tr, te, penalty)).sum(1)
                out[split + "_" + name + str(penalty)] = np.c_[prob(q[:, :7]), prob(q[:, 7:11]), q[:, 11:].clip(0, 1)]
        print(split)
    np.savez(store("pulse"), **out)


if __name__ == "__main__":
    main()
