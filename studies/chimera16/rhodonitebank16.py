"""Rhodonite. How does a first gun wound resolve in the next two seconds?

First unique opposing HP link by gun in three seconds, including a
same-tick lethal hit. Keep ties, quiet periods and early endings in the
null class. Use 128 ticks after first damage, including the contact tick,
for death of each participant by any cause. A trade requires a gun kill
of the counterpart and then a gun return by the fallen player's ally
within 96 ticks, surviving the return tick and before the horizon.

After an immediate gun kill choose the instant branch. Otherwise order
the next positive opposing gun damage to either player. The same hitter,
the injured player, their respective helpers, and ties or no additional
damage complete six branches. Ignore hits to other players. Help is a
temporal description only. Early deaths freeze counts. All future
events and pose labels are outcomes only. Development preplant reads.
"""

import numpy as np
from cerussitephase16 import flow
from lazulitescore16 import OUT, setup
from perovskitebank16 import read as shots
from rhodonitecover16 import FILE as COVER

FILE = OUT / "rhodonitebank-labels-local.npz"
STEP = ("instant", "follow", "return", "assist", "rescue", "other")
STATE = ("both", "hitter", "injured", "neither")
BINS = (15, 31, 63, 192)


def build():
    z, b, u, fr, use = setup()
    f = flow(b)
    n = len(u)
    row = np.arange(n)
    r, t = z["r"][u], z["tick"][u]
    first = f["first"]
    ok = (first <= 192) & f["hit"].any(1)
    pair = f["hit"].argmax(1)
    a = pair // 5
    v = pair % 5 + 5 * (a < 5)
    stop = first + 128
    d = b["d"]
    da, dv = d[row, a], d[row, v]
    assert (np.minimum(da, dv)[ok] >= first[ok]).all()
    lost = da <= stop
    down = dv <= stop
    state = np.where(ok, 2 * lost + down, 4)
    with np.load(OUT / "popfire-local.npz") as g:
        log = g["events"]
    lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
    killer = np.full((n, 10), 10)
    step = np.full(n, 5)
    helper = np.full(n, 10)
    lag = np.full(n, 999)
    damage = np.zeros(n, int)
    for j in np.flatnonzero(ok):
        _, tick, s, w, gun, kind, hp = log[lo[j] : hi[j]].T
        dt = tick - t[j]
        legal = (dt >= first[j]) & (dt <= stop[j]) & (gun == 1) & (s >= 0) & (w >= 0) & (s // 5 != w // 5)
        gone = legal & (kind == 1)
        killer[j, w[gone]] = s[gone]
        hurt = legal & (kind == 0) & (hp > 0)
        damage[j] = hp[hurt & (dt == first[j])].sum()
        if dv[j] == first[j] and killer[j, v[j]] == a[j]:
            step[j] = 0
            lag[j] = first[j]
            continue
        nxt = hurt & (dt > first[j]) & ((w == a[j]) | (w == v[j]))
        if not nxt.any():
            continue
        at = dt[nxt].min()
        edges = np.unique(10 * s[nxt & (dt == at)] + w[nxt & (dt == at)])
        if len(edges) != 1:
            continue
        hitter, target = divmod(edges.item(), 10)
        step[j] = 1 if hitter == a[j] else 2 if hitter == v[j] else 3 if target == v[j] else 4
        helper[j] = hitter
        lag[j] = at
    assert (damage[ok] > 0).all()

    def trade(x, y):
        actor = killer[row, x]
        fall = d[row, x]
        when = d[row, y]
        return (
            ok
            & (killer[row, y] == x)
            & (actor < 10)
            & (actor != y)
            & (fall > when)
            & (fall <= when + 96)
            & (d[row, actor.clip(max=9)] > fall)
        )

    revenge = trade(a, v)
    answer = trade(v, a)
    assert not ((revenge | answer) & (state != 3)).any()
    assert not ((step == 0) & ~down).any()
    with np.load(COVER) as g:
        np.testing.assert_array_equal(g["u"], u)
        rays = np.zeros((n, 50, 16), bool)
        rays[b["possible"]] = g["seen"]
    active = rays[..., 0]
    opened = active[row, pair] & ok
    broken = opened & ~rays[row, pair, 14] & (np.minimum(da, dv) > 32)
    age = shots(b)["age"]
    lead = np.minimum(first, b["action"])
    print("events/first/ties", ok.sum(), ok[use["first"]].sum(), ((first <= 192) & f["tie"]).sum())
    print(
        STATE,
        np.bincount(state),
        STEP,
        np.bincount(step[ok]),
        "trade",
        revenge.sum(),
        answer.sum(),
        "break",
        broken.sum(),
    )
    return dict(
        u=u,
        r=r,
        t=t,
        a=a,
        v=v,
        pair=pair,
        reverse=f["reverse"],
        ok=ok,
        state=state,
        step=step,
        helper=helper,
        lag=lag,
        damage=damage,
        first=first,
        lead=lead,
        active=active,
        opened=opened,
        broken=broken,
        age=age,
        d=d,
        killer=killer,
        live=b["live"],
        possible=b["possible"],
        trade=revenge | answer,
        win=b["win_t"].astype(bool),
        gap=b["gap"],
    )


def read():
    with np.load(FILE) as g:
        return dict(g)


def masks(o, use):
    return dict(
        all=use["all"],
        first=use["first"],
        lull=o["age"].min(1) >= 16,
        exposed=o["active"].any(1),
        hidden=~o["active"].any(1),
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
