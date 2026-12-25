"""Time, magnitude and target of damage before a kill. Development only."""

import numpy as np
from gapfresh16 import rotate
from worldbroad16 import OUT, core, development
from worldpoolhp16 import ablate as previous
from worldpooltrade16 import main as run


def windows(row, p, q, delta):
    t = core()
    d = development()[0]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    tick = t["tick"] + delta
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    stats = np.zeros((len(key), 10, 10, 3, 2))
    for k in np.unique(row):
        lo, hi = np.searchsorted(log[:, 0], [key[k], key[k] + 1])
        _, stamp, s, v, gun, kind, hp = log[lo:hi].T
        age = tick[k] - stamp
        ok = (age > 0) & (age <= 64) & (s >= 0) & (v >= 0) & (gun == 1) & (kind == 0) & (hp > 0)
        group = np.searchsorted([16, 32], age[ok])
        np.add.at(stats[k], (s[ok], v[ok], group), np.c_[np.ones(ok.sum()), hp[ok] / 100])
    return stats[row, p, q]


def main(audit=None, prefix="worldpoolclock16", nested=None):
    cache = {}

    def ablate(models, aggregate, desc, health, row, p, q, after, hp, delta):
        prior = previous(models, aggregate, desc, health, row, p, q, after, hp)
        if not cache:
            cache["events"] = windows(row, p, q, delta)
        ev = cache["events"]
        recent = ev[:, :2].sum(1)
        np.testing.assert_array_equal(recent[:, 0] > 0, desc[:, 2])
        base = prior["noHit"][0]
        damage = prior["damage"][0]
        n = len(after)
        index = np.full((n, 10, 10), -1)
        index[row, p, q] = np.arange(len(row))
        rev = index[row, q, p]
        other = index[row, p, rotate(after)[row, q]]
        np.testing.assert_array_equal(rev[rev], np.arange(len(row)))
        np.testing.assert_array_equal(np.sort(other), np.arange(len(row)))
        size = np.bincount(row, minlength=n) / 2

        def net(x):
            return np.bincount(row, np.where(p < 5, 1.0, -1.0) * x, minlength=n)

        def summary(x):
            z = net(x)
            return np.c_[z, z / size.clip(1)]

        count, loss = recent.T

        def pressure(idx):
            # Same outgoing damage totals, reassigned to another target when possible.
            weight = desc[:, 0]
            return np.c_[net(loss[idx] * weight), net(loss[idx] * desc[rev, 0]), net(loss[idx] * (count[rev] > 0))]

        fields = {
            "base": base,
            "damage": damage,
            "controlled": prior["controlled"][0],
            "distinct": prior["total"][0],
            "events": np.c_[base, summary(count)],
            "hp": np.c_[base, summary(loss)],
            "directed": np.c_[base, summary(loss), summary(count)],
            "unsigned": np.c_[base, np.bincount(row, loss, minlength=n), np.bincount(row, count, minlength=n)],
            "recent": np.c_[base, summary(ev[:, 0, 1])],
            "earlier": np.c_[base, summary(ev[:, 1, 1])],
            "old": np.c_[base, summary(ev[:, 2, 1])],
            "timed": np.c_[base, summary(ev[:, 0, 1]), summary(ev[:, 1, 1])],
            "plusHP": np.c_[damage, summary(loss)],
            "plusCount": np.c_[damage, summary(count)],
            "plusTime": np.c_[damage, summary(ev[:, 0, 1]), summary(ev[:, 1, 1])],
            "plusOld": np.c_[damage, summary(ev[:, 2, 1])],
            "aligned": np.c_[damage, summary(loss), pressure(np.arange(len(row)))],
            "swapped": np.c_[damage, summary(loss), pressure(other)],
        }
        np.testing.assert_allclose(net(loss[other]), net(loss), atol=1e-8)
        return {name: (x, 30) for name, x in fields.items()}

    run(ablate, prefix, reference="damage", timed=True, audit=audit, nested=nested)


if __name__ == "__main__":
    main()
