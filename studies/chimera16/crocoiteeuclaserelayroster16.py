"""As-of compact round state and subsequent live exchange labels on a fixed grid."""

import numpy as np
from crocoiteeuclasenorthnav16 import store as north
from crocoiteeuclaseorbitgear16 import gear
from crocoiteeuclaserelayweight16 import OUT, panel, store


def labels(n):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, g, v, gun, kind, damage = f["events"].T
    idx = (kind == 1) & (v >= 0) & (v < 10)
    keys = np.sort((100 * r[idx].astype(np.int64) + v[idx]) * 10**7 + t[idx])
    start = (100 * n["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + n["tick"][:, None]
    delay = np.r_[keys, 10**17][np.searchsorted(keys, start, "right")] - start
    return np.minimum(9999, delay)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("grid")) as a, np.load(store("ray")) as r, np.load(north("nav")) as src:
        n = {k: a[k] for k in ["r", "tick", "elapsed", "age", "bomb", "x", "i", "cue"]}
        x = n["x"][:, -1].astype(float)
        hp = x[:, :, 0] / 100
        live = hp > 0
        ct = live[:, 5:]
        kit, gren = gear(d, dict(r=n["r"], live=live, t=n["tick"], start=n["tick"] - n["elapsed"]))
        gear0 = src["state"][n["i"], :, 1] * live

        def total(v):
            return v.reshape(-1, 2, 5).sum(2)

        def best(v):
            return v.reshape(-1, 2, 5).max(2)

        def net(v):
            return v[:, 0] - v[:, 1]

        def both(v):
            return np.c_[v, net(v)]

        count = total(live)
        age = n["age"] / 2624
        remaining = 41 * (1 - age)
        dist = np.linalg.norm(x[:, :, 2:5] - n["bomb"][:, None], axis=2)
        approach = np.exp(-dist / 900) * live
        slack = remaining[:, None] - dist[:, 5:] / 230 - np.where(kit, 5, 10)
        tight = np.where(ct, slack, -100).max(1)
        static = np.c_[both(count), both(total(hp)), both(total(gear0)), age, age**2, kit.any(1), net(count) * age]
        access = np.c_[
            static,
            both(best(approach)),
            both(total(approach)),
            np.maximum(0, 10 - tight) / 10,
            tight < 0,
            (approach[:, 5:] * kit).max(1),
        ]
        off = np.arange(10)[:, None] // 5 != np.arange(10) // 5
        legal = live[:, :, None] & live[:, None] & off

        def vision(lag):
            key = str(lag)
            sight = r["wall" + key] & ~r["smoke" + key] & legal
            focus = np.exp(-r["angle" + key] / 10)
            clear = 1 - (r["flash" + key] / 2).clip(0, 1)
            hit = focus * sight * clear[:, :, None]
            return np.c_[
                both(best(hit.max(2))),
                both(total(hit.max(2))),
                both(total(sight.any(2))),
                both(total(sight.sum(1) > 1)),
                both(total((1 - clear) * live)),
            ]

        def reports():
            return np.hstack([both(total(v * live)) for v in n["cue"].any(1).transpose(2, 0, 1)])

        delay = labels(n)
        assert not ((delay <= 128) & ~live).any()
        print(len(delay), (delay <= 128).sum(), (delay <= 64).sum())
        np.savez(
            store("roster"),
            static=static,
            access=access,
            sight=vision(0),
            stale=vision(32),
            sound=reports(),
            delay=delay,
            live=live,
        )


if __name__ == "__main__":
    main()
