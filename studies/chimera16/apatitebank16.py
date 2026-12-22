"""Apatite. One three-second race for the whole round state.

Choose the first opposing gun kill and identify its ordered pair from
all 50 possible shooter-victim edges. Same-tick multi-victim firsts
count with no unique event. Keep 96 ticks for an opposing gun trade
by another teammate surviving the return tick or killer survival until
then or round end. Also label the first positive gun damage edge as
an auxiliary task, without filtering on future contact. Development.
"""

import numpy as np
from danburitescore16 import OUT, setup

FILE = OUT / "apatitebank-labels-local.npz"
TASK = ("kill", "live", "trade", "late", "safe", "hit")
BINS = (31, 63, 192)


def build():
    z, b, u, _, _ = setup()
    n = len(u)
    r = z["r"][u]
    t = z["tick"][u]
    row = np.arange(n)
    live = b["live"]
    d = z["dead_ext"][u]
    src = z["killer_ext"][u]
    lag = np.where(src < 10, d, 999)
    first = lag.min(1)
    tie = ((lag == first[:, None]).sum(1) > 1) & (first <= 192)
    valid = (first <= 192) & ~tie
    v = np.where(valid, lag.argmin(1), 10)
    a = np.where(valid, src[row, v.clip(max=9)], 10)
    dead = d[row, a.clip(max=9)]
    resp = src[row, a.clip(max=9)]
    survived = valid & (dead > first + 96)
    trade = valid & (dead > first) & ~survived & (resp < 10) & (resp != v) & (d[row, resp.clip(max=9)] > dead)
    late = valid & (first >= 64)
    y = np.stack([valid, survived, trade, late, late & ~trade], 1)
    k = np.where(valid, 5 * a + v % 5, 50)
    slot = np.arange(50)
    edge = k[:, None] == slot
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    hit = np.zeros((n, 50))
    tick = np.full(n, 999)
    for i, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tt, s, w, gun, kind, hp = raw[l:h].T
        dt = tt - t[i]
        ok = (dt > 0) & (dt <= 192) & (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (w >= 0) & (w // 5 != s // 5)
        if not ok.any():
            continue
        tick[i] = dt[ok].min()
        ok &= dt == tick[i]
        picks = np.unique(5 * s[ok] + w[ok] % 5)
        hit[i, picks] = 1 / len(picks)
    flags = np.concatenate([edge[..., None] & y[:, None], hit[..., None]], -1)
    alive = live.reshape(n, 2, 5)
    possible = (alive[..., None] & alive[:, ::-1, None]).reshape(n, 50)
    assert not (flags * ~possible[..., None]).any()
    assert (a[valid] // 5 != v[valid] // 5).all()
    print("ties", tie.sum(), "first gun", np.bincount(np.searchsorted(BINS, first[valid])), TASK, flags.sum((0, 1)))
    return dict(
        u=u,
        live=live,
        possible=possible,
        tie=tie,
        lag=first,
        a=a,
        v=v,
        fall=dead,
        reply=np.where(trade, resp, 10),
        y=flags,
        tick=tick,
        win_t=b["win_t"],
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
