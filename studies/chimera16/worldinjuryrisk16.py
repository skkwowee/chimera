"""First cross-team gun damage and deaths after confirmed cover. Development only."""

from functools import partial

import numpy as np
from worldinjurypressure16 import data, degrees, evaluate, pressure, rotate, score_models, test


def outcomes(z, ix, t, cover, a, b, log, *, include_end=False):
    n = len(ix)
    stop = np.minimum(z["remaining"][ix] - cover + int(include_end), z["plant"][ix] - t)
    assert (stop >= 0).all() and (stop[cover > 0] > 0).all()
    # First opposing gun damage to either original participant while both are alive.
    first = np.full((n, 4), 999)
    death = np.full((n, 2), 999)
    for i, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[i]
        ok = (dt > 0) & (dt <= 64) & (dt < stop[i])
        for j, p in enumerate((b[i], a[i])):
            death[i, j] = dt[ok & (kind == 1) & (v == p)].min(initial=999)
        hurt = (
            ok & (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (s < 10) & (s // 5 != v // 5) & (dt <= death[i].min())
        )
        for j, (target, source) in enumerate(((b[i], a[i]), (a[i], b[i]))):
            for k, mask in enumerate((s == source, s != source)):
                first[i, 2 * j + k] = dt[hurt & (v == target) & mask].min(initial=999)
    earliest = first.min(1)
    win = (first == earliest[:, None]) & (earliest[:, None] <= 64)
    tie = win.sum(1) > 1
    win[tie] = False
    print("ties, no event, stops, deaths", tie.sum(), (earliest > 64).sum(), (stop <= 64).sum(), (death <= 64).sum(0))
    stamps = {
        name: np.where(win[:, j], first[:, j], 999) for j, name in enumerate(["repeat", "flank", "return", "rescue"])
    }
    stamps.update(injured_death=death[:, 0], shooter_death=death[:, 1])
    return stamps


def risk(d, z, ix, t, cover, a, b, x, now, prev, log, quiet, models, clear, shots):
    n = len(d)
    r = np.arange(n)
    stamps = outcomes(z, ix, t, cover, a, b, log)
    tasks = {name: v <= 64 for name, v in stamps.items()}
    for g in (quiet, ~quiet):
        print(g.sum(), {name: int(v[g].sum()) for name, v in tasks.items()})
    live = now[:, :, 5] > 0
    other = live & (np.arange(10) != a[:, None]) & (np.arange(10) != b[:, None])

    def features(angles):
        result = []
        for p in (b, a):
            enemies = other & (np.arange(10) // 5 != p[:, None] // 5)
            line = clear[r, :, p] & enemies
            aim = angles[r, :, p] * line
            result.extend([line.any(1), aim.max(1), (aim * shots).max(1)])
        return np.column_stack(result)

    def facing(src):
        y = now.copy()
        y[:, :, 3:5] = src
        return features(np.exp(-degrees(y) / 16))

    base = np.c_[models["base"], now[r, a, 5] / 100, now[r, a, 7] / 5000, now[r, b, 7] / 5000]
    visible = features(np.ones_like(clear))[:, [0, 2, 3, 5]]
    bank = dict(
        base=base,
        nofire=np.c_[models["nofire"], base[:, -3:]],
        line=np.c_[base, visible],
        aim=np.c_[base, facing(now[:, :, 3:5])],
        peer=np.c_[base, facing(now[r[:, None], rotate(live), 3:5])],
        frozen=np.c_[base, facing(prev[:, :, 3:5])],
    )
    print("other opponents with line", visible.sum(0))
    pairs = (
        [(k, "rate") for k in bank]
        + [(k, "base") for k in bank if k != "base"]
        + [("aim", k) for k in ("peer", "frozen", "line")]
    )
    score_models(d, t, cover, {k: v + cover for k, v in stamps.items()}, bank, tasks, pairs, "worldinjuryrisk16")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=partial(test, extension=partial(pressure, extension=risk))))
