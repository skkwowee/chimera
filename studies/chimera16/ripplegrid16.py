"""Development injury clocks. Predict from the end of the impact tick only.

Order columns by the injured player and the shooter. Kill labels include
all causes and stop at round end. Count a player still alive at the end
as surviving the horizon. Keep frag direction, damage and team margins
separate. Repeated hits in different episodes can share outcomes.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development
from refugeflash16 import build
from refugegrid16 import read as injuries
from refugeline16 import lines


def read():
    with np.load(OUT / "ripplegrid-local.npz") as f:
        return dict(f)


def events(z):
    data = np.load(OUT / "popfire-local.npz")["events"]
    data = data[data[:, 5] < 2]
    assert (np.diff(data[:, 0]) >= 0).all()
    n = len(z["r"])
    lag = np.full((n, 10), 999, int)
    killer = np.full((n, 10), -1, int)
    hit = np.full((n, 10, 10), 999, int)
    for p, (r, t, left) in enumerate(zip(z["r"], z["tick"], z["remaining"], strict=True)):
        a, b = np.searchsorted(data[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, amount = data[a:b].T
        dt = tick - t
        use = (dt > 0) & (dt <= 320) & (j >= 0)
        assert (dt[use] <= left).all()
        dead = use & (kind == 1)
        assert len(j[dead]) == len(np.unique(j[dead]))
        lag[p, j[dead]] = dt[dead]
        killer[p, j[dead]] = i[dead]
        harm = use & (kind == 0) & (gun == 1) & (i >= 0) & (i // 5 != j // 5) & (amount > 0)
        np.minimum.at(hit[p], (i[harm], j[harm]), dt[harm])
    return lag, killer, hit


def base(z, x):
    v = x[:, :, 5] > 0
    own = np.arange(10) // 5 == z["j"][:, None] // 5

    def pair(arr):
        return np.stack([(arr * v * m).sum(1) for m in [own, ~own]], 1)

    live = pair(v)
    assert (live > 0).all()
    hp = pair(x[:, :, 5]) / 100
    kit = pair(x[:, :, 7]) / 4500
    ct = z["j"] >= 5
    t = (z["tick"] - z["start"]) / 64
    urgency = np.exp((t - 115) / 15)
    roles = np.column_stack([z["j"], z["i"]])
    q = np.arange(len(x))[:, None]
    total = live.sum(1)
    margin = live[:, 0] - live[:, 1]
    state = np.c_[
        live,
        live == 1,
        hp,
        kit,
        pair(x[:, :, 6]) / 100,
        (live == 1) * hp,
        margin * 5 / total,
        ct,
        t / 115,
        urgency,
        urgency * (2 * ct - 1) * 4,
        (t >= 105) * (2 * ct - 1),
    ]
    local = np.c_[x[q, roles, 5] / 100, x[q, roles, 7] / 4500, x[q, roles, 6] / 100, z["dmg"] / 100]
    return state, local, live, own


def assemble(d):
    raw = injuries()
    w = {k: h for h, k in enumerate(raw["off"])}
    _, z, design, outcomes, _, detail = build(d, raw)
    u = np.arange(len(z["r"]))
    i = z["i"]
    j = z["j"]
    lag, killer, hit = events(z)
    x = z["x"][:, w[0]]
    live = x[:, :, 5] > 0
    assert not ((lag <= 320) & ~live).any()
    paired = lag[u[:, None], np.c_[j, i]]
    np.testing.assert_array_equal(hit[u, i, j] <= 32, outcomes["repeat32"])
    np.testing.assert_array_equal(hit[u, j, i] <= 32, outcomes["return32"])
    np.testing.assert_array_equal(paired[:, 0] > 64, outcomes["survive_end"])
    state, local, count, own = base(z, x)
    f = lines()
    idx = np.flatnonzero(f["valid"][:, w[0]] & f["valid"][:, w[-1]])
    for k in ["r", "tick"]:
        np.testing.assert_array_equal(f[k][idx], z[k])
    g = f["forward"][idx, w[0]]
    back = f["back"][idx, w[0]]
    aim = degrees(x)
    micro = []
    # How much can each endpoint already threaten the other?
    for p, q, v in [(i, j, g), (j, i, back)]:
        angle = aim[u, p, q]
        h = x[u, p]
        aligned = np.exp(-angle / 6)
        micro.extend(
            [
                h[:, 8] < 2,
                h[:, 8] == 0,
                h[:, 9],
                h[:, 10],
                h[:, 11],
                v / 4,
                v > 0,
                aligned,
                np.exp(-angle / 22),
                aligned * (v > 0),
                aligned * (h[:, 8] > 0),
            ]
        )
    action = np.column_stack(
        [
            *micro,
            detail["shot"],
            np.minimum(detail["volume"], 5) / 5,
            np.log1p(detail["distance"]) - 6,
            detail["assist"],
            detail["prespeed"] / 120,
        ]
    )
    # Fixed feature scales avoid preprocessing on test matches.
    history = design["base"].astype(float)
    history[:, 1] /= 100
    history[:, 2] /= 100
    history[:, 11] = np.minimum(history[:, 11], 10) / 5
    for k in (14, 29):
        history[:, k : k + 4] /= [100, 100, 4500, 30]
        history[:, k + 8 : k + 10] /= 120
    print("ranges", np.round(abs(history).max(0), 1), flush=True)
    utility = design["fresh"][:, -7:]
    assert np.isfinite(history).all() and np.max(abs(history)) < 30
    extra = hit[u, :, i].copy()
    extra[u, j] = 999
    rel = np.column_stack([hit[u, i, j], hit[u, j, i], extra.min(1)])
    side = np.where(own, 0, 1)
    deaths = np.stack([np.where(side == k, lag, 999).min(1) for k in [0, 1]], 1)
    win = outcomes["win"]
    record = {k: z[k] for k in ["r", "i", "j", "dmg", "tick", "start", "remaining"]}
    record.update(
        lag=lag,
        killer=killer,
        hit=hit,
        pair=paired,
        deaths=deaths,
        rel=rel,
        win=win,
        state=state,
        local=local,
        count=count,
        own=own,
        now=x,
        action=action,
        history=history,
        utility=utility,
    )
    rows = []
    for dt in (8, 16, 32, 64, 128, 192, 320):
        m = z["remaining"] >= dt
        observed = z["x"][:, w[dt], :, 5] > 0
        mismatch = m[:, None] & ((live & (lag > dt)) != observed)
        for group, clock in [("pair", paired), ("team", deaths)]:
            code = (clock[:, 0] <= dt).astype(int) + 2 * (clock[:, 1] <= dt)
            for k in range(4):
                take = code == k
                rows.append(
                    dict(
                        dt=dt,
                        group=group,
                        loss=k,
                        n=take.sum(),
                        rounds=np.unique(z["r"][take]).size,
                        wins=win[take].sum(),
                        rate=win[take].mean(),
                        early=(~m[take]).sum(),
                        missing=mismatch[take].sum(),
                        repeat=(rel[take, 0] <= dt).sum(),
                        reply=(rel[take, 1] <= dt).sum(),
                        assist=(rel[take, 2] <= dt).sum(),
                    )
                )
    return record, pd.DataFrame(rows)


def main():
    t, tab = assemble(development()[0])
    assert len(t["r"]) == 10981
    np.savez(OUT / "ripplegrid-local.npz", **t)
    tab.to_csv(OUT / "ripplegrid.csv", index=False)
    print(tab.query("dt==64").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
