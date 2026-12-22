"""Bayberry. Observe the ten players again 32 and 64 ticks after impact.

Keep a clock only if C4 remains on the ground with no pickup by the
update or a confirmed first fatal drop has occurred by then with no
intervening pickup. Require both sides still alive, observed health
consistent with death logs and the round still running. A new drop
uses the last four-tick sample strictly before death. A manual release
uses Aster's fixed yaw projection. Compare stale and refreshed geometry
on the same roster with the same current health and packet history.
All late actions remain labels only. Keep the original +320 deadline.
"""

import numpy as np
from asterbank16 import views
from bayberrynet16 import OUT, data, development, outcomes
from salalbank16 import geometry
from yarrowbaygrid16 import GRID

CACHE = OUT / "bayberrybank-local.npz"


def signals(t, grid, clock):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    bits = np.zeros((len(lo), 10, 4, 6), "f")
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, dst, weapon, kind, hp = ev[l:h].T
        lag = tick - t["clock"][b]
        use = (lag > clock[b] - 32) & (lag <= clock[b]) & (src >= 0)
        fire = use & (kind == 2) & (weapon > 0)
        step = use & (kind == 3)
        hit = use & (kind == 0) & (weapon > 0) & (hp > 0) & (dst >= 0) & (src // 5 != dst // 5)
        q = (lag - clock[b] + 31) // 8
        for j, (valid, k) in enumerate([(fire, src), (step, src), (hit, src), (hit, dst)]):
            bits[b, k[valid], q[valid], j] = 1
        keep = step | fire
        if not keep.any():
            continue
        who = src[keep]
        tt = lag[keep]
        right = (tt + 3) // 4
        left = right - 1
        xyz = grid[b, :, :, :3]
        v = xyz[left] + (xyz[right] - xyz[left]) * ((tt - 4 * left) / 4)[:, None, None]
        gap = np.linalg.norm(v - v[np.arange(len(who)), who, None], axis=2)
        ok = (gap <= np.where(fire[keep, None], 2000, 1100)) & (np.arange(10) != who[:, None])
        friend = ok & (np.arange(10) // 5 == who[:, None] // 5)
        idx = q[keep, None] * 20 + np.arange(10) * 2 + fire[keep, None]
        reports = (np.bincount(idx[ok], minlength=80) > 0) & (np.bincount(idx[friend], minlength=80) == 0)
        bits[b, :, :, 4:] = reports.reshape(4, 10, 2).transpose(1, 0, 2)
    return bits[np.arange(len(lo))[:, None], t["order"]]


def main():
    t, b = data()
    d = development()[0]
    with np.load(GRID) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        grid = f["x"]
    parts = []
    for u in (32, 64):
        ids = b["active"] & (b["release"] <= u) & (b["acquire"] > u) & (b["end"] > u)
        live = t["dt"] > u
        ok = live.reshape(len(ids), 2, 5).any(2).all(1)
        match = (live == (grid[np.arange(len(ids))[:, None], u // 4, t["order"], 5] > 0)).all(1)
        print("available", u, ids.sum(), (ids & ok & match).sum())
        i = np.flatnonzero(ids & ok & match)
        parts.append(np.c_[i, np.full(len(i), u)])
    ids, clock = np.vstack(parts).T
    grid = grid[ids]
    t = {k: x[ids] for k, x in t.items()}
    b = {k: x[ids] for k, x in b.items()}
    n = len(ids)
    r = np.arange(n)
    row = r[:, None]
    live = t["dt"] > clock[:, None]
    pos = grid[r[:, None, None], (clock[:, None, None] + np.array([-32, -16, -8, 0])) // 4, t["order"][:, :, None]]
    seconds = np.rint(t["context"][:, 1].astype(float) * 90 * 64) / 64 + clock / 64
    times = seconds[:, None] + np.array([-0.5, -0.25, -0.125, 0])
    geom = geometry(d, pos.transpose(0, 2, 1, 3), t["r"], times)
    sig = signals(t, grid, clock)
    record = b["record"].copy()
    record[:, 1] += clock / 64
    new = b["held"]
    previous = (b["release"][new] - 1) // 4
    last = grid[r[new], previous, b["holder"][new]]
    assert (last[:, 5] > 0).all()
    record[new, :4] = np.c_[
        np.ones(new.sum()), (clock[new] - b["release"][new]) / 64, np.ones(new.sum()), np.zeros(new.sum())
    ]
    record[new, 4:] = last[:, :4]
    current = t["context"].copy()
    current[:, 1] = seconds / 90
    before = t["pos"][:, :, :4].copy()
    before[:, :, 3, 5:] = pos[:, :, 3, 5:]
    outside = live[row, t["order"]]

    def build(x):
        state = dict(t, pos=x, context=current, live=live)
        return views(state, d, record, np.zeros(n, bool), b["holder"])

    motion = build(pos)
    static = build(before)
    np.testing.assert_array_equal(static["target"], motion["target"])
    check = dict(b, release=clock, held=np.zeros(n, bool))
    v = outcomes(t, check)
    y = v["y"]
    y[:, 4:14] = t["dt"][row, t["order"]] <= clock[:, None] + 128
    y[:, 15] = y[:, 16]
    y[:, 14] = np.where(b["who"] < 5, 2 * b["who"] + (b["acquire"] >= clock + 64), 10)
    y[:, 0] = np.where(y[:, 14] < 10, y[:, 14] * 2 + b["safe"], 20)
    assert np.all(outside[r, b["who"]] | (b["who"] == 5))
    result = dict(
        e=t["e"],
        ids=ids,
        age=clock,
        live=live,
        pos=pos,
        geom=geom,
        signal=sig,
        record=record,
        target=motion["target"],
        reach=motion["reach"],
        stale=static["reach"],
        context=current,
        before=before,
        y=y,
        lag=v["lag"] - clock[:, None],
    )
    if CACHE.exists():
        with np.load(CACHE) as f:
            for k, a in result.items():
                np.testing.assert_array_equal(f[k], a)
    else:
        np.savez(CACHE, **result)
    print("n, new, acquired", len(ids), new.sum(), (b["who"] < 5).sum())


if __name__ == "__main__":
    main()
