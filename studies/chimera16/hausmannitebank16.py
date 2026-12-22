"""Hausmannite. Track the live race to a trade on multiple clocks.

Begin at the Pyrolusite reading zero to seven ticks after a gun kill.
Take further looks 8, 16 and 32 ticks later, only when reachable on
the original anchor's exact 8-tick grid, still preplant with killer
and rivals alive. Never select the initial cohort on future eligibility.
At each look update all live players, keep the fallen ally's last
pre-death location for spacing, and retain a common deadline of kill
+96 ticks. Subsequent survival ends at trade +96 or round end. Stop
at round end throughout. Use only development demos and spectator
information. Current poses and smoke are proxies for lines and not
evidence of perception. No future report enters the feature grids.
"""

import time

import numpy as np
from braunitecue16 import labels, outside
from braunitestage16 import CACHE
from pyrolusitecue16 import OUT, cohort, history, inputs, prefix, sight, summary, window

FILE = CACHE / "hausmannitebank-race-local.npz"
STEP = (0, 8, 16, 32)


def locate(b, base):
    off = b["off"]
    ix, k = np.where(
        (off[None, :] >= 0)
        & (off[None, :] <= 64)
        & (b["remaining"][:, None] > off)
        & (b["tick"][:, None] + off < b["plant"][:, None])
    )
    r = b["r"][ix]
    t = b["tick"][ix] + off[k]
    keep = np.unique(r * 10**7 + t, return_index=True)[1]
    ix, k, r, t = (v[keep] for v in (ix, k, r, t))
    keys = r * 10**7 + t
    assert (np.diff(keys) > 0).all()
    row = np.searchsorted(keys, base["r"] * 10**7 + base["tick"])
    np.testing.assert_array_equal(t[row], base["tick"])
    np.testing.assert_array_equal(r[row], base["r"])
    np.testing.assert_array_equal(b["x"][ix[row], k[row]], base["x"][:, 0])
    return ix[row], off[k[row]]


def refresh(b, base, ix, start, d, e):
    r = base["r"]
    t = base["tick"] + d
    offset = start + d
    p = base["killer"]
    q = base["victim"]
    tick = base["tick"] - base["age"]
    possible = (offset <= 64) & (b["remaining"][ix] > offset) & (t < b["plant"][ix])
    u = np.flatnonzero(possible)
    offsets = offset[u, None] - np.array([0, 8, 16])
    at = np.searchsorted(b["off"], offsets)
    np.testing.assert_array_equal(b["off"][at], offsets)
    x = b["x"][ix[u, None], at].copy()
    live = x[:, 0, :, 5] > 0
    v = live[np.arange(len(u)), p[u]] & (live & (np.arange(10) // 5 != p[u, None] // 5)).any(1)
    a = u[v]
    r, t, p, q, tick = (m[a] for m in (r, t, p, q, tick))
    x = x[v]
    row = np.arange(len(x))
    frame = base["frame"].iloc[a].reset_index(drop=True).copy()
    frame["seconds"] += d / 64
    seen = []
    for k in (0, 2):
        h = frame.assign(seconds=frame.seconds - k / 8)
        seen.append(sight(dict(cur=x[:, k], live=x[:, k, :, 5] > 0, frame=h)))
    # Only the position of the previously killed player is referenced.
    x[row, 1, q, :3] = base["x"][a, 1, q, :3]
    z = dict(r=r, tick=t, age=t - tick, killer=p, victim=q, frame=frame, x=x, seen=np.stack(seen, 1), **prefix(e, r, t))
    return z, a


def outcomes(z, e):
    r, t, p, q, x, frame = (z[k] for k in ("r", "tick", "killer", "victim", "x", "frame"))
    tick = t - z["age"]
    row = np.arange(len(t))
    i, ev = window(e, r, t, 96)
    _, clock, src, dst, gun, kind, dmg = ev.T
    lag = clock - t[i]
    rival = np.where(src == p[i], dst, src)
    valid = (
        (gun == 1)
        & (src >= 0)
        & (dst >= 0)
        & (src // 5 != dst // 5)
        & ((p[i] == src) | (p[i] == dst))
        & (clock <= tick[i] + 96)
    )
    hit = valid & (kind == 0) & (dmg > 0)

    def first(mask):
        out = np.full(len(p), 999)
        np.minimum.at(out, i[mask], lag[mask])
        return out

    hp = first(hit)
    top = hit & (lag == hp[i])
    ties = np.bincount(i[top], minlength=len(p)) > 1
    best = top & ~ties[i]
    role = np.full(len(p), -1)
    role[i[best]] = rival[best]
    outgoing = np.zeros(len(p), bool)
    outgoing[i[best]] = src[best] == p[i[best]]
    double = first(valid & (kind == 1) & (src == p[i]))
    trade = first(valid & (kind == 1) & (dst == p[i]))
    ok = role >= 0
    assert (x[row[ok], 0, role[ok], 5] > 0).all()
    y = dict(role=role, outgoing=outgoing, double=double < 999, trade=trade < 999, win=frame.win.to_numpy() == (p < 5))
    return y, dict(hp=hp, double=double, trade=trade)


def encode(z, anchor, dt, e):
    y, lag = outcomes(z, e)
    a, r, b, forms, current, _ = inputs(z)
    compact, _ = summary(z, a, r, b, forms)
    others, has, open_ = outside(z, a, r)
    m = labels(z, y, a, r)
    n = len(anchor)
    slot = r % 5

    def grid(v):
        out = np.zeros((n, 5, *v.shape[1:]), "f")
        out[a, slot] = v
        return out

    assert len(a) == grid(np.ones(len(a))).sum()

    def winner(flag):
        s = np.full(n, 5)
        s[a[flag]] = slot[flag]
        return s

    traded = winner(m["opponent"])
    np.testing.assert_array_equal(traded < 5, y["trade"])
    first = np.where(y["role"] < 0, 10, 2 * (y["role"] % 5) + y["outgoing"])
    safe = winner(m["survive"])
    counter = winner(m["back"])
    blocked = ~np.any(grid(current[:, :, 0]).astype(bool), axis=(1, 2))
    live = grid(np.ones(len(r))).astype(bool)
    return dict(
        r=z["r"],
        tick=z["tick"],
        anchor=anchor,
        dt=np.full(n, dt),
        killer=z["killer"],
        victim=z["victim"],
        age=z["age"],
        live=live,
        compact=compact.astype("f"),
        state=z["x"][:, 0].astype("f"),
        blocked=blocked,
        base=grid(b),
        audio=grid(forms["audio"]),
        motion=grid(forms["motion"]),
        stale=grid(forms["stale"]),
        wrong=grid(forms["wrong"]),
        static=grid(forms["current"]),
        reverse=grid(forms["reverse"]),
        rival=grid(forms["rival_only"]),
        shooter=grid(forms["killer_only"]),
        support=grid(others["full"]),
        quiet=grid(others["mute"]),
        near=grid(others["current"]),
        older=grid(others["stale"]),
        shift=grid(others["wrong"]),
        back=grid(others["reverse"]),
        first=first,
        trader=traded,
        safe=safe,
        counter=counter,
        double=y["double"],
        win=y["win"],
        route=grid(m["route"]).astype("i8"),
        hp=lag["hp"],
        trade=lag["trade"],
        second=lag["double"],
    )


def read():
    with np.load(FILE) as f:
        return dict(f)


def run():
    start = time.monotonic()
    d, base, y, lag = cohort()
    b = history()
    ix, off = locate(b, base)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    pack = []
    for dt in STEP:
        if dt == 0:
            z, a = base, np.arange(len(base["r"]))
        else:
            z, a = refresh(b, base, ix, off, dt, e)
        if dt == 0:
            np.testing.assert_array_equal(a, np.arange(len(base["r"])))
            np.testing.assert_array_equal(z["seen"], base["seen"])
            check, times = outcomes(z, e)
            for key in check:
                np.testing.assert_array_equal(check[key], y[key])
            for key in lag:
                np.testing.assert_array_equal(lag[key], times[key])
        v = encode(z, a, dt, e)
        pack.append(v)
        print(dt, len(a), sum(v["trader"] < 5), round(time.monotonic() - start, 2), flush=True)
    both = {k: np.concatenate([a[k] for a in pack]) for k in pack[0]}
    assert (both["live"] <= both["live"][both["anchor"]]).all()
    assert np.isfinite(both["audio"]).all() and np.isfinite(both["support"]).all()
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **both)
    print("total", len(both["r"]), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
