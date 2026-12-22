"""Aragonite. Forecast the next exchange after a wound and its replies.

Take a new clock at wound +0, +1 and +2 s while preplant. Include
fatal wounds and clocks with only one survivor on a side. Keep the
lowest victim index on simultaneous qualifying wounds. Prefix uses
current and past sampled positions only. Smoke and sight lines are
proxies. Step and shot events do not prove perception or intent.

Label the first unique opposing firearm kill within two seconds,
regardless of any intervening plant. No kill or simultaneous first
kills share the residual class. Check if a teammate of that victim
gun-kills the killer strictly later, within 96 ticks of the kill and
by round end. Resolve only the first opponent killed. No future data
are used as inputs. Development matches only, spectator review.
"""

import time

import numpy as np
from aragoniteitem16 import FILE as ITEMS
from aragoniteitem16 import OUT, clocks, development
from aragoniteitem16 import read as history
from ripplekit16 import travel
from scoroditevalue16 import sight

FILE = OUT / "aragonitebank-fights-local.npz"


def read():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(ITEMS) as f:
        for k in ("r", "tick", "age", "ix"):
            np.testing.assert_array_equal(z[k], f[k])
        z["kit"] = f["kit"]
    return z


def window(events, r, t, limit):
    key = events[:, 0] * 10**7 + events[:, 1]
    start = r * 10**7 + t
    lo, hi = np.searchsorted(key, [start + 1, start + limit + 1])
    count = hi - lo
    a = np.repeat(np.arange(len(r)), count)
    return a, events[np.arange(len(a)) + (hi - count.cumsum())[a]]


def label(e, r, t, live):
    rr, tt, i, j, gun, kind, _ = e.T
    kill = e[(kind == 1) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)]
    key = kill[:, 0] * 10**7 + kill[:, 1]
    k = np.searchsorted(key, r * 10**7 + t + 1)
    first = kill[k.clip(max=len(key) - 1)]
    lag = first[:, 1] - t
    valid = (k < len(key)) & (first[:, 0] == r) & (lag <= 128)
    tie = valid & (key[(k + 1).clip(max=len(key) - 1)] == key[k.clip(max=len(key) - 1)]) & (k + 1 < len(key))
    use = valid & ~tie
    n = len(t)
    u = np.arange(n)
    src, dst = first[:, 2:4].T
    assert (live[u, src] & live[u, dst] & (lag > 0))[use].all()
    # Matching a victim to the unique event of their death gives its killer.
    death = kill[:, 0] * 10 + kill[:, 3]
    assert len(death) == len(np.unique(death))
    order = death.argsort()
    who = r * 10 + src
    pos = order[np.searchsorted(death[order], who).clip(max=len(order) - 1)]
    delta = kill[pos, 1] - first[:, 1]
    trade = use & (death[pos] == who) & (delta > 0) & (delta <= 96) & (kill[pos, 2] != dst)
    print("first, trade, ties", use.sum(), trade.sum(), tie.sum(), flush=True)
    return dict(
        src=np.where(use, src, -1),
        dst=np.where(use, dst, -1),
        lag=np.where(use, lag, 9999),
        trade=trade,
        back=np.where(trade, kill[pos, 2], -1),
        delay=np.where(trade, delta, 9999),
    )


def prefix(e, r, t):
    a, events = window(e, r, t - 128, 128)
    _, tick, i, j, gun, kind, dmg = events.T
    age = t[a] - tick
    n = len(r)
    # Emitters in four past quarter-second bins. Use poses at 0, 16, 32 and 64 ticks back.
    emit = np.zeros((n, 4, 2, 10), bool)
    for g, m in enumerate([kind == 3, (kind == 2) & (gun == 1)]):
        p = m & (age < 64) & (i >= 0)
        emit[a[p], age[p] // 16, g, i[p]] = True
    valid = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    hit = valid & (kind == 0) & (gun == 1) & (dmg > 0)
    dead = valid & (kind == 1) & (gun == 1)
    fired = (kind == 2) & (gun == 1) & (i >= 0)

    def history(id_, mask):
        out = np.full((n, 10), 200)
        np.minimum.at(out, (a[mask], id_[mask]), age[mask])
        return out

    activity = np.stack([history(i, fired), history(i, hit), history(j, hit), history(i, dead)], -1)
    last = np.full((n, 10, 10), 200)
    np.minimum.at(last, (a[hit], i[hit], j[hit]), age[hit])
    loss = np.full((n, 10), 200)
    np.minimum.at(loss, (a[dead], j[dead]), age[dead])
    prior = np.full((n, 10), -1)
    prior[a[dead], j[dead]] = i[dead]
    counter = np.zeros((n, 10), bool)
    # Recent killer of a teammate may now be exposed to a return kill.
    d = np.flatnonzero(dead)
    row = a[d]
    traded = (loss[row, i[d]] < age[d]) & (age[d] - loss[row, i[d]] <= 96) & (prior[row, i[d]] != j[d])
    counter[row[traded], prior[row[traded], i[d[traded]]]] = True
    return dict(emit=emit, activity=activity.astype("i2"), last_hit=last.astype("i2"), counter=counter)


def main():
    b = history()
    ix, h = clocks(b)
    d = development()[0]
    t = b["tick"][ix] + h
    r = b["r"][ix]
    frame = d.iloc[r].reset_index(drop=True)
    sec = (t - b["start"][ix]) / 64
    # Exact offsets only, all at or before the reading.
    offsets = h[:, None] - np.array([0, 16, 32, 64])
    loc = np.searchsorted(b["off"], offsets)
    np.testing.assert_array_equal(b["off"][loc], offsets)
    x = b["x"][ix[:, None], loc]
    live = x[:, 0, :, 5] > 0
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    print("rows", len(ix), flush=True)
    inputs = prefix(e, r, t)
    labels = label(e, r, t, live)
    start = time.monotonic()
    lines = []
    for j in [0, 1]:
        frame["seconds"] = sec - j * 0.25
        lines.append(sight(dict(cur=x[:, j], live=x[:, j, :, 5] > 0, frame=frame)))
        print("sight", j, round(time.monotonic() - start, 1), flush=True)
    dist = []
    for j in [0, 2]:
        out, _ = travel(d, dict(r=r, now=x[:, j]))
        dist.append(out[..., 0])
        print("routes", j, round(time.monotonic() - start, 1), flush=True)
    np.savez_compressed(
        FILE,
        ix=ix,
        age=h,
        r=r,
        tick=t,
        x=x,
        sec=sec,
        live=live,
        seen=np.stack(lines, 1),
        dist=np.stack(dist, 1),
        i=b["i"][ix],
        j=b["j"][ix],
        win=frame.win.to_numpy().astype(bool),
        plant=b["plant"][ix] - t,
        **inputs,
        **labels,
    )


if __name__ == "__main__":
    main()
