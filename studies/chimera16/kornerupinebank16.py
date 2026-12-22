"""Kornerupine. Who is in position by the time the plant completes?

Label all distinct Sugilite preplant clocks in fixed T then CT order.
At plant, use the player's actual 3D position relative to the recorded
bomb marker. Give every participant a live and a within-750 flag.
Measure subsequent cross-team gun HP given or taken over five seconds.
Clean requires outgoing first and alive at five seconds or round end.
Trade requires a gun death in those five seconds and another ally
killing that killer by gun within 96 further ticks, surviving the reply.
All future clocks and geometry are outcomes only. Development.
"""

import numpy as np
from fuseclock16 import rounds
from history16 import development
from iolitenet16 import data
from sugiliteplant16 import OUT, add, locations

FILE = OUT / "kornerupinebank-labels-local.npz"
TASK = ("live", "near", "fight", "clean", "trade", "support", "contest")


def build(z):
    u, lag, site, win = locations(z)
    n = len(u)
    host = z["r"][u]
    d = development()[0]
    wanted = set(host[site < 2])
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lookup = {}
    for r, t, bomb, x, _ in rounds(d):
        if r not in wanted:
            continue
        alive = x[0, :, 0] > 0
        dist = np.linalg.norm(x[0, :, 2:5] - bomb, axis=1)
        near = (dist <= 750) & alive
        side = near.reshape(2, 5).sum(1)
        support = near & (side.repeat(5) > 1)
        contest = support & (side[::-1].repeat(5) > 0)
        l, h = np.searchsorted(raw[:, 0], [r, r + 1])
        _, clock, s, v, gun, kind, hp = raw[l:h].T
        dt = clock - t
        active = (dt > 0) & (dt <= 416)
        lost = active & (kind == 1) & (v >= 0)
        duel = active & (gun == 1) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        hit = duel & (kind == 0) & (hp > 0) & (dt <= 320)
        dead, give, take = np.full((3, 10), 999)
        dead[v[lost]] = dt[lost]
        killer = np.full(10, 10)
        killer[v[lost & duel]] = s[lost & duel]
        np.minimum.at(give, s[hit], dt[hit])
        np.minimum.at(take, v[hit], dt[hit])
        fight = (give <= 320) | (take <= 320)
        clean = (give < take) & (dead > 320)
        other = killer.clip(max=9)
        helper = killer[other]
        delay = dead[other] - dead
        trade = (dead <= 320) & (killer < 10) & (helper < 10) & (helper != np.arange(10)) & (delay > 0) & (delay <= 96)
        trade &= dead[helper.clip(max=9)] > dead[other]
        flags = np.stack([alive, near, fight, clean, trade, support, contest], 1) & alive[:, None]
        lookup[r] = t, flags, dist
    assert set(lookup) == wanted
    y = np.zeros((n, 10, len(TASK)), bool)
    dist = np.zeros((n, 10), "f")
    for i in np.flatnonzero(site < 2):
        t, y[i], dist[i] = lookup[host[i]]
        assert t == lag[i] + z["tick"][u[i]]
    active = z["pos"][u, 2, :, 5][np.arange(n)[:, None], z["order"][u]] > 0
    print("plant observations", np.bincount(site), "conflicts", (y[:, :, 0] & ~active).sum(), flush=True)
    assert not (y[:, :, 0] & ~active).any()
    count = y[:, :, 0].reshape(n, 2, 5).sum(2)
    ratio = np.sign(count[:, 0] - count[:, 1])
    print(TASK, y.sum((0, 1)), flush=True)
    return dict(
        u=u,
        lag=lag,
        plant_site=site,
        win_t=win,
        roles=y,
        distance=dist,
        at_read=active,
        state=np.where(site == 2, 6, site * 3 + ratio + 1),
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build(add(data())))
