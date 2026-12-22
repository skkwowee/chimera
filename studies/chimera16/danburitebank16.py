"""Danburite. Race to a plant, round end and first gun casualty.

Use every distinct Kornerupine preplant pause. Resolve at first of
actual plant completion and round end. No-plant T and CT wins split
by recorded outcome, irrespective of reason. No claim about attempted
plants. Separately resolve first opposing gun death strictly before this
endpoint and at most eight seconds from the read, including one on the
round-ending tick when no plant. Ties share credit. Retain the full
96 tick gun reply window even if a plant intervenes. Development only.
"""

import numpy as np
from history16 import OUT, development
from iolitenet16 import data
from kornerupinebank16 import FILE as LAST
from sugilitenet16 import add

FILE = OUT / "danburitebank-labels-local.npz"
BINS = (192, 512, 1024, 2048)


def build(z):
    with np.load(LAST) as f:
        b = dict(f)
    u = b["u"]
    d = development()[0]
    r, tick = z["r"][u], z["tick"][u]
    end = np.zeros(len(d), int)
    for (series, demo), frame in d.groupby(["series", "demo"]):
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            end[frame.index] = f["rounds"][frame["round"].to_numpy() - 1, 1]
    left = end[r] - tick
    lag = b["lag"]
    plant = np.isfinite(lag)
    duration = np.minimum(lag, left).astype(int)
    print("times", duration.min(), duration.max(), "early", np.sum(plant & (lag > left)))
    assert (duration > 0).all() and not (plant & (lag > left)).any()
    # Plant, unplanted T win, unplanted CT win.
    event = np.where(plant, 0, 2 - b["win_t"]).astype(int)
    phase = np.searchsorted(BINS, duration)
    n = len(u)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    loss = np.full((n, 10), 10000)
    shooter = np.full((n, 10), 10)
    lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
    for i, (a, c) in enumerate(zip(lo, hi, strict=True)):
        _, t, k, v, g, kind, _ = log[a:c].T
        dt = t - tick[i]
        dead = (kind == 1) & (v >= 0) & (dt > 0) & (dt <= 608)
        gun = dead & (g == 1) & (k >= 0) & (k // 5 != v // 5)
        loss[i, v[dead]] = dt[dead]
        shooter[i, v[gun]] = k[gun]
    np.testing.assert_array_equal(np.where(loss <= 288, loss, 999), z["dead_ext"][u])
    row = np.arange(n)[:, None]
    foe = shooter.clip(max=9)
    ret = shooter[row, foe]
    reply = loss[row, foe] - loss
    trade = (shooter < 10) & (ret < 10) & (ret != np.arange(10)) & (reply > 0) & (reply <= 96)
    trade &= loss[row, ret.clip(max=9)] > loss[row, foe]
    eligible = (loss <= 512) & (shooter < 10) & (loss < lag[:, None])
    delay = np.where(eligible, loss, 10000).min(1)
    first = eligible & (loss == delay[:, None])
    assert not (first & ~b["at_read"]).any()
    label = first / first.sum(1, keepdims=True).clip(1)
    none = delay > 512
    assert (none | (delay <= duration)).all()
    # Fallback classes for plant first, terminal T/CT or still waiting.
    null = np.eye(4)[np.where(duration <= 512, event, 3)] * none[:, None]
    flags = z["items"][u][row, z["order"][u]]
    print(
        "events",
        np.bincount(event),
        "clock",
        np.bincount(phase),
        "null",
        null.sum(0),
        "victim",
        first.sum(),
        "ties",
        (first.sum(1) > 1).sum(),
        "traded",
        (first & trade).sum(),
        flush=True,
    )
    return dict(
        u=u,
        win_t=b["win_t"],
        duration=duration,
        event=event,
        phase=phase,
        victim=label,
        delay=delay,
        trade=trade & first,
        null=null,
        items=flags,
        live=b["at_read"],
        killer=shooter,
        reply=reply,
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build(add(data())))
