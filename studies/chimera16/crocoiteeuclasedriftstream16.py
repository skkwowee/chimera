"""Reconstruct action histories from demo events up to each fixed read, even without a kill."""

import numpy as np
from crocoiteeuclasecordhorizon16 import OUT, rotate
from crocoiteeuclasedriftclock16 import DELAYS, load, store


def ledger(b, z):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, dmg = f["events"].T
    data = {}
    for tag, event, actor, mass in (
        ("hurt", kind == 0, dst, dmg),
        ("give", (kind == 0) & (gun == 1), src, dmg),
        ("shot", kind == 2, src, None),
        ("step", kind == 3, src, None),
        ("kill", kind == 1, dst, None),
    ):
        valid = event & (actor >= 0) & (actor < 10)
        key = (100 * r[valid].astype(np.int64) + actor[valid]) * 10**7 + t[valid]
        order = np.argsort(key)
        data[tag] = (key[order], np.r_[0, np.cumsum(mass[valid][order])] if mass is not None else None)
    ix = b["s"]
    clock = (100 * z["r"][ix, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][ix, None]

    def count(tag, start, end):
        keys, cum = data[tag]
        a = np.searchsorted(keys, clock + start, "right")
        b = np.searchsorted(keys, clock + end, "right")
        return b - a if cum is None else cum[b] - cum[a]

    return count


def diff(p):
    t, c = p[:, :5], p[:, 5:]
    return np.c_[t.sum(1) - c.sum(1), t.max(1) - c.max(1)]


def main():
    b, z, _, _ = load()
    with np.load(store("clock")) as f:
        f = dict(f)
    count = ledger(b, z)
    out = {}
    for delay in DELAYS:
        k = str(delay) + "_"
        read = delay + 32
        j = f[k + "new"]
        age = f[k + "age"]
        x = z["x"][b["s"][j], np.where(z["off"] == 32)[0].item()]
        after = read - age[:, None]
        dead = count("kill", after, read) > 0
        alive = b["alive"][j] & ~dead
        health = (x[:, :, 5] - count("hurt", after, read)).clip(0, 100) * alive / 100
        stock = x[:, :, 7] / 4500 * alive
        out[k + "hp"] = np.c_[diff(health), diff(stock), diff(alive.astype(float)), diff((health <= 0.3) * alive * 1.0)]
        row = np.arange(len(j))[:, None]
        rot = rotate(alive)

        def cue(t, alive=alive):
            return [
                np.minimum(count(name, t - 16, t) / scale, 1) * alive
                for name, scale in (("step", 1), ("shot", 3), ("hurt", 60), ("give", 60))
            ]

        def combine(early, late, health=health, stock=stock):
            step, shot, hurt, give = early
            walk, fire, take, deal = late
            support = fire.reshape(-1, 2, 5).sum(2).repeat(5, axis=1) - fire
            return np.hstack(
                [
                    diff(q)
                    for q in (
                        step * fire,
                        shot * fire,
                        hurt * fire,
                        give * fire,
                        shot * walk,
                        hurt * walk,
                        shot * take,
                        step * take,
                        fire * health,
                        walk * health,
                        fire * stock,
                        hurt * support,
                        shot * support,
                        fire * support,
                    )
                ]
            )

        recent = cue(read)
        early = cue(read - 16)
        for tag, a in (("early", early), ("recent", recent), ("stale", cue(read - 32))):
            out[k + tag] = np.hstack([diff(q) for q in a])
        out[k + "react"] = combine(early, recent)
        out[k + "wrong"] = combine([q[row, rot] for q in early], recent)
        out[k + "reverse"] = combine(recent, early)
        print(delay, (dead.any(1) & f[k + "live"]).sum())
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(store("stream"), **out)


if __name__ == "__main__":
    main()
