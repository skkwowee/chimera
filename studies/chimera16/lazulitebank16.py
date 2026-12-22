"""Lazulite. Who takes the next gun kill and keeps a manpower gain?

Keep every distinct preplant read. Count casualties from any cause
over five seconds, or through the end if earlier. A gain means the
other side lost more players, regardless of starting numbers. Identify
the first opposing gun kill and allow 96 further ticks for a gun trade
by a different surviving teammate. A first kill is retained when that
side has a gain at five seconds. Multiple same-tick first casualties
by opposing guns count as unresolved. All outcomes are development only.
"""

import numpy as np
from apatitescore16 import OUT, setup

FILE = OUT / "lazulitebank-labels-local.npz"
TASK = ("kill", "live", "trade", "retain", "late", "quiet", "lost", "quick")
BINS = (31, 63, 127, 192, 320)


def build():
    z, b, u, _, _ = setup()
    n = len(u)
    row = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    r = z["r"][u]
    t = z["tick"][u]
    d = np.full((n, 10), 999)
    src = np.full((n, 10), 10)
    action = np.full(n, 999)
    hurt = np.full(n, 999)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    for i, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, v, gun, kind, hp = ev[l:h].T
        dt = tick - t[i]
        use = (dt > 0) & (dt <= 416)
        gone = use & (kind == 1) & (v >= 0)
        d[i, v[gone]] = dt[gone]
        opp = use & (v >= 0) & (s >= 0) & (v // 5 != s // 5)
        killed = gone & opp & (gun == 1)
        src[i, v[killed]] = s[killed]
        damage = opp & (kind == 0) & (hp > 0)
        shot = use & (gun == 1) & (kind == 2) & (s >= 0)
        action[i] = dt[shot | damage | gone].min(initial=999)
        hurt[i] = dt[damage].min(initial=999)
    lag = np.where(src < 10, d, 999)
    first = lag.min(1)
    tie = ((lag == first[:, None]).sum(1) > 1) & (first <= 320)
    valid = (first <= 320) & ~tie
    v = np.where(valid, lag.argmin(1), 10)
    a = np.where(valid, src[row, v.clip(max=9)], 10)
    dead = d[row, a.clip(max=9)]
    resp = src[row, a.clip(max=9)]
    survived = valid & (dead > first + 96)
    trade = valid & (dead > first) & ~survived & (resp < 10) & (resp != v) & (d[row, resp.clip(max=9)] > dead)
    lost = (d <= 320).reshape(n, 2, 5).sum(2)
    gap = lost[:, 1] - lost[:, 0]
    delta = np.sign(gap) * np.where(a < 5, 1, -1)
    gain = valid & (delta > 0)
    flags = np.stack(
        [
            valid,
            survived,
            trade,
            gain,
            gain & (first >= 64),
            gain & (action >= 64),
            valid & (delta < 0),
            gain & (first < 32),
        ],
        1,
    )
    pick = np.where(valid, 5 * a + v % 5, 50)[:, None] == np.arange(50)
    y = flags[:, None, :] & pick[..., None]
    assert not (y & ~b["possible"][..., None]).any()
    assert not ((d <= 320) & ~b["live"]).any()
    np.testing.assert_array_equal(np.where(first <= 192, a, 10), b["a"])
    np.testing.assert_array_equal(np.where(first <= 192, v, 10), b["v"])
    print(TASK, flags.sum(0), "ties", tie.sum(), "net", np.bincount(1 + np.sign(gap)))
    print(
        "unique",
        len(np.unique(np.c_[r, t + first, a, v][valid], axis=0)),
        "trade retain",
        np.sum(trade & gain),
        "live lose",
        np.sum(survived & ~gain),
    )
    return dict(
        u=u,
        live=b["live"],
        possible=b["possible"],
        a=a,
        v=v,
        lag=first,
        tie=tie,
        fall=dead,
        reply=np.where(trade, resp, 10),
        action=action,
        hurt=hurt,
        d=d,
        gap=gap,
        y=y,
        win_t=b["win_t"],
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
