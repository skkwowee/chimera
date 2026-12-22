"""Sinhalite. Which players respond to the latest gun death?

Use Danburite preplant clocks 32 ticks after a gun kill. The marker
is the casualty's last sampled position 8 ticks before death (fall back to 16 or 32 ticks), replaced
by the tick before death for verified C4 drops. Flag drops still
unresolved at the read via pickups through this tick only. Recovery
labels use the first later inventory-confirmed pickup in Recovergrid.
Track approach, first arrival, damage, survival and replies. Labels
include early round endings. Death-site proximity does not imply a
pickup or intent. All information after the read is outcome only.
"""

import numpy as np
from anatasebank16 import load, tracks
from danburitescore16 import OUT, setup

FILE = OUT / "sinhalitebank-labels-local.npz"
TASK = ("close", "enter", "hold", "reach", "deal", "take", "kill", "safe", "live", "retreat")


def build():
    z, b, u, fr, use = setup()
    e, log = load()
    keys = {(r, t): i for i, (r, t) in enumerate(zip(e["r"], e["tick"], strict=True))}
    r = z["r"][u]
    t = z["tick"][u]
    j = z["fallen"][u]
    k = z["initiator"][u]
    ix = [keys[a, c - 32] for a, c in zip(r, t, strict=True)]
    n = len(t)
    row = np.arange(n)
    x = tracks(e)[ix]
    live = b["live"]
    np.testing.assert_array_equal(x[:, 7], z["pos"][u, 2][row[:, None], z["order"][u]])
    marker = x[row, 2, j, :3].copy()
    print("prior status", (x[row, 2, j, 5] <= 0).sum(), flush=True)
    old = x[row[:, None], np.arange(3), j[:, None]]
    at = np.where(old[..., 5] > 0, np.arange(3), -1).max(1)
    print("missing marker", (at < 0).sum())
    marker = old[row, at.clip(0), :3]
    marker[at < 0] = x[row[at < 0], 3, j[at < 0], :3]
    with np.load(OUT / "recovergrid-local.npz") as f:
        drops = {(a, c, h): i for i, (a, c, h) in enumerate(zip(f["r"], f["tick"], f["who"], strict=True))}
        match = np.array([drops.get((a, c - 32, h), -1) for a, c, h in zip(r, t, j, strict=True)])
        known = match >= 0
        where = match.clip(0)
        marker[known] = f["x"][where[known], 2, j[known], :3]
        wait = f["wait"][where]
        opened = known & ((wait < 0) | (wait > 32))
        confirmed = f["confirmed"][where]
        picked = opened & (wait > 32) & confirmed
        picker = np.where(picked, f["picker"][where], -1)
        pickup = np.where(picked, wait - 32, 10000)
    has = np.arange(10)[None] == picker[:, None]
    assert not (has & ~live).any()
    ally = live & (np.arange(10) // 5 == j[:, None] // 5)
    assert not (has & ~ally).any()
    active = live[row, k]
    eligible = ally & active[:, None]
    dist = np.linalg.norm(x[:, 7:, :, :3] - marker[:, None, None, :], axis=3)
    ok = x[:, 7:, :, 5] > 0
    death = z["dead_ext"][u]
    valid = (death[:, None, :] > np.arange(13)[None, :, None] * 8) & ok
    initial = dist[:, 0]
    best = np.where(valid, dist, 1e6).min(1)
    close = (initial - best >= 120) & live
    enter = (initial > 200) & (best <= 200) & live
    hold = (initial <= 200) & (dist[:, -1] <= 200) & valid[:, -1] & live
    retreat = (dist[:, -1] >= initial + 120) & valid[:, -1] & live
    by = (dist <= 120) & valid & live[:, None]
    reach = by.any(1)
    first = np.where(by, np.arange(13)[None, :, None] * 8, 999).min(1)
    give, take = np.full((2, n, 10), 999)
    lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
    for a, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, v, gun, kind, hp = log[l:h].T
        dt = tick - t[a]
        hit = (dt > 0) & (dt <= 192) & (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        out = hit & (v == k[a])
        inc = hit & (s == k[a])
        np.minimum.at(give[a], s[out], dt[out])
        np.minimum.at(take[a], v[inc], dt[inc])
    deal = (give <= 192) & eligible
    harm = (take <= 192) & eligible
    trade = (z["killer_ext"][u, k, None] == np.arange(10)) & (death[row, k, None] <= 96) & eligible
    safe = deal & (give < take) & (death > 192)
    y = np.stack([close, enter, hold, reach, deal, harm, trade, safe, live & (death > 192), retreat], 2)
    print(TASK, y.sum((0, 1)), flush=True)
    print("drop", known.sum(), opened.sum(), picked.sum(), (pickup <= 320).sum(), "live", eligible.sum(), flush=True)
    return dict(
        u=u,
        marker=marker,
        k=k,
        j=j,
        live=live,
        eligible=eligible,
        ally=ally,
        known=known,
        opened=opened,
        pickup=pickup,
        picker=picker,
        has=has,
        first=first,
        give=give,
        take=take,
        initial=initial,
        best=best,
        y=y,
        death=death,
        win_t=b["win_t"],
        plant=b["event"] == 0,
        lag=b["duration"],
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
