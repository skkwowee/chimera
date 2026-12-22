"""Benitoite. Damage, exact kill and trade labels for a quiet duo.

After the read, find the first cross-side firearm HP loss within
96 ticks involving either candidate. Split simultaneous first hits
equally across distinct directed edges. The aggressor must personally
kill the first victim by tick 192 with a firearm for conversion. Clean
requires surviving through tick 192 or round end. Trade requires another
opponent to kill this aggressor by gun strictly after the conversion,
within 96 ticks of it and by tick 192, surviving at least that tick.
Neither quiet lead nor any of these later events are inputs. Development.
"""

import numpy as np
from anatasebank16 import BANK, OUT

RESULT = OUT / "benitoitebank-labels-local.npz"
TASK = ("hit", "kill", "clean", "trade", "late", "alone")


def make(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    n = len(z["r"])
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    when = np.full((n, 2, 5, 2), 999, np.int16)
    dead = np.full((n, 10), 999, np.int16)
    killer = np.full((n, 10), 10, int)
    first = np.full(n, 999, np.int16)
    for a, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, t, s, v, gun, kind, hp = raw[l:h].T
        lag = t - z["tick"][a]
        work = (lag > 0) & (lag <= 192)
        death = work & (kind == 1) & (v >= 0)
        dead[a, v[death]] = lag[death]
        duel = work & (gun == 1) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        entry = duel & (kind == 1)
        killer[a, v[entry]] = s[entry]
        hp = duel & (kind == 0) & (hp > 0) & (lag <= 96)
        allfire = work & (gun == 1) & (kind == 2)
        for b, c in enumerate(z["i"][a]):
            for k, (p, o) in enumerate(((s, v), (v, s))):
                ok = hp & (p == c)
                np.minimum.at(when[a, b, :, k], o[ok] % 5, lag[ok])
            first[a] = min(first[a], lag[allfire & (s == c)].min(initial=999))
    row = np.arange(n)
    np.testing.assert_array_equal(when[..., 1].min(2), z["incoming"])
    np.testing.assert_array_equal(dead[row[:, None], z["order"]] <= 96, z["down"] <= 96)
    lag = when.min((1, 2, 3))
    hit = (when == lag[:, None, None, None]) & (when <= 96)
    a, b, c, d = np.nonzero(hit)
    one = z["i"][a, b]
    two = z["order"][a, c + 5]
    i, j = np.where(d == 0, one, two), np.where(d == 0, two, one)
    assert (z["pos"][a, 2, c + 5, 5] > 0).all()
    tick = dead[a, j]
    fall = dead[a, i]
    kill = (killer[a, j] == i) & (tick >= lag[a])
    ret = killer[a, i]
    trade = kill & (ret < 10) & (ret != j) & (fall > tick) & (fall - tick <= 96) & (dead[a, ret.clip(max=9)] > fall)
    clean = kill & (fall > 192)
    lead = np.minimum(first, lag)
    late = lead[a] >= 64
    alone = (d == 1) & (first[a] > lag[a])
    y = np.zeros((*hit.shape, len(TASK)), "f")
    y[a, b, c, d] = np.stack([np.ones_like(kill), kill, clean, trade, late, alone], 1)
    y /= hit.sum((1, 2, 3), keepdims=True).clip(1)[..., None]
    assert (y[..., 2] + y[..., 3] <= y[..., 1]).all()
    print("events and ties", (lag <= 96).sum(), (hit.sum((1, 2, 3)) > 1).sum(), flush=True)
    print("outgoing and incoming", y.sum((0, 1, 2)), flush=True)
    return dict(r=z["r"], tick=z["tick"], y=y, lag=lag, lead=lead, first=first, dead=dead, killer=killer)


if __name__ == "__main__":
    with np.load(BANK) as z:
        a = make(dict(z))
    np.savez(RESULT, **a)
