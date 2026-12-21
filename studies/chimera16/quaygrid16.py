"""At 8 Hz, derive action proxies before and after a held pause.

A candidate input is FIRE or USE with C4 selected, inside the zone
and alive. Future runs require two successive samples, from +8 through
+320 inclusive. The first run can be a continuation and is flagged if
already active at cutoff. A break requires two non-active samples by
+320, the player alive at both, no plant in the next 32 ticks after
last active sample, and continuing play. This is an input gap, not
a recorded plant abort or evidence of intent. All training and test
data are development only. Separate inputs from future scoring fields.
"""

import numpy as np
import pandas as pd
from history16 import OUT
from oaknet16 import read
from passagegrid16 import read as times
from quayread16 import path

FILE = OUT / "quaygrid-local.npz"


def load(z):
    n = len(z["r"])
    past = np.zeros((n, 17, 10, 5), np.uint8)
    future = np.zeros((n, 80, 10, 5), np.uint8)
    seen = np.zeros(n, int)
    for k in range(83):
        with np.load(path(k)) as f:
            ix = np.searchsorted(z["r"], f["r"])
            np.testing.assert_array_equal(f["r"], z["r"][ix])
            seen[ix] += 1
            past[ix], future[ix] = f["past"], f["future"]
    assert (seen == 1).all()
    np.testing.assert_array_equal(z["live"], past[:, -1, :, 4] > 0)
    return past, future


def signal(v):
    return (v[:, :, :, 0] > 0) & (v[:, :, :, 1] > 0) & v[:, :, :, 2:4].any(3)


def inputs(past, live):
    def pack(v):
        selected = v[:, :, :, 0] > 0
        zone = v[:, :, :, 1] > 0
        go = signal(v)
        fire = v[:, :, :, 2] > 0
        use = v[:, :, :, 3] > 0
        held = selected & (fire | use)
        out = []
        for b in (selected, go, held, zone, fire, use):
            out.extend([b[:, -1], b[:, -4:].mean(1), b[:, :4].mean(1)])
        out.extend([(go[:, -1] & go[:, -2]), (selected[:, -1] & ~selected[:, 0])])
        return np.stack(out, 2).astype("f") * live[:, :, None]

    return pack(past[:, -8:]), pack(past[:, 1:9])


def labels(z, past, future):
    t = times()
    np.testing.assert_array_equal(z["r"], t["r"])
    end = t["remaining"]
    delay = t["delay"] * 64
    tick = np.arange(8, 321, 8)
    allowed = (tick < delay[:, None]) & (tick < end[:, None])
    go = signal(future[:, :40]) & allowed[:, :, None]
    assert go.sum(2).max() <= 1 and not go[:, :, 5:].any()
    run = go[:, :-1] & go[:, 1:]
    start = np.where(run, tick[:-1, None], 999).min(1)
    candidate = start < 999
    assert not candidate[~z["live"]].any()
    # Only record the first such run, then the first missing sample.
    who = start.argmin(1)
    first = start.min(1)
    current = go[np.arange(len(who)), :, who]
    stop = np.where((~current) & (tick > first[:, None]), tick, 999).min(1)
    hp = future[np.arange(len(who)), :, who, 4]
    j = np.where(stop < 999, stop // 8 - 1, 0)
    u = np.arange(len(who))
    gap = (stop <= 312) & (~current[u, (j + 1).clip(max=39)]) & (delay > stop + 24) & (end > stop + 24)
    survived = (hp[u, j] > 0) & (hp[u, j + 1] > 0)
    released = gap & survived
    died = gap & ~survived
    entry = first <= 320
    assert not ((released | died) & ~entry).any()
    active = signal(past)[:, -1].any(1)
    drawn = past[:, -1, :, 0].any(1)
    completed = delay <= 320
    return dict(
        active=active,
        drawn=drawn,
        completed=completed,
        entry=entry,
        first=first,
        who=who,
        stop=stop,
        released=released,
        died=died,
        delay=delay,
        candidate=candidate,
    )


def main():
    z = read()
    past, future = load(z)
    x, lag = inputs(past, z["live"])
    y = labels(z, past, future)
    np.savez(FILE, r=z["r"], x=x, lag=lag, **y)
    table = []
    for name, k in dict(
        all=y["active"] | ~y["active"],
        active=y["active"],
        idle=~y["active"],
        drawn=y["drawn"] & ~y["active"],
        undrawn=~y["drawn"],
        gap=y["released"],
    ).items():
        row = dict(scope=name, n=k.sum(), rounds=len(np.unique(z["group"][k])))
        for key in ["active", "entry", "completed", "died", "released"]:
            row[key] = y[key][k].sum()
        row.update(
            both=(y["entry"] & y["completed"] & k).sum(),
            later=((y["delay"] <= 640) & k).sum(),
            early=((y["first"] < 64) & k).sum(),
            win=(z["target"][k] % 2).mean(),
        )
        table.append(row)
    result = pd.DataFrame(table)
    print(result.to_string(index=False))
    result.to_csv(OUT / "quaygrid.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
