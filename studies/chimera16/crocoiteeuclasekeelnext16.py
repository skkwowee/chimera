"""First strictly subsequent all-cause death, survival and first directed damage."""

import numpy as np
from crocoiteeuclasekeelaccess16 import data, loom, read, store
from crocoiteeuclaseloomlabel16 import events


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    p = read("pair", loom)
    val = read("value", loom)
    i, j, h, dt = [z[k] for k in ["i", "j", "h", "dt"]]
    r = n["r"][i]
    tick = n["tick"][i] + dt
    rr, t, g, v, gun, kind, dmg = events()
    good = (kind == 1) & (v >= 0) & (v < 10)
    ix = np.flatnonzero(good)
    keys = rr * 10**7 + t
    ix = ix[np.argsort(keys[ix])]
    base = r.astype(np.int64) * 10**7 + tick
    left = np.searchsorted(keys[ix], base, "right")
    delay = np.minimum(9999, np.r_[keys[ix], 10**17][left] - base)
    loc = ix[left.clip(max=len(ix) - 1)]
    unique = np.searchsorted(keys[ix], base + delay, "right") == left + 1
    mask = delay <= 128
    legal = mask & unique & (gun[loc] == 1) & (g[loc] >= 0) & (g[loc] < 10) & (g[loc] // 5 != v[loc] // 5)
    trade = legal & (v[loc] == j) & (g[loc] != h)
    repeat = legal & (g[loc] == j)
    assert val["trade"][trade].all() and val["repeat"][repeat].all()
    assert (delay[trade] == p["kill"][trade]).all() and (delay[repeat] == p["repeat"][repeat]).all()
    u = p["u"]
    who = p["g"]
    win = trade[u] & (g[loc[u]] == who)
    lose = repeat[u] & (v[loc[u]] == who)
    live = z["x"][:, -1, :, 0] > 0
    later = np.where(live, f["delay"][i] - dt[:, None], 9999)
    assert (later > 0).all()
    np.testing.assert_array_equal(delay.clip(max=129), later.min(1).clip(max=129))
    alive = live & (later > 128)
    side = h // 5
    ally = np.arange(10) // 5 == side[:, None]
    own = (later <= 128) & ally
    foe = (later <= 128) & ~ally
    state = np.select([trade, repeat, mask], [1, 2, 3], 0)
    print(np.bincount(state), win.sum(), lose.sum(), (mask & ~unique).sum())
    assert win.sum() == trade.sum() and lose.sum() == repeat.sum()
    resolved = (p["hurt"] < p["taken"]) & (p["hurt"] <= 64) & (p["hurt"] <= delay[u])
    lost = (p["taken"] < p["hurt"]) & (p["taken"] <= 64) & (p["taken"] <= delay[u])
    print(resolved.sum(), lost.sum())
    np.savez(
        store("next"),
        delay=delay,
        state=state,
        win=win,
        lose=lose,
        alive=alive,
        later=later,
        own=own.sum(1),
        foe=foe.sum(1),
        resolved=resolved,
        lost=lost,
    )


if __name__ == "__main__":
    main()
