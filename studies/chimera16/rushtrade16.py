"""Delayed trade attempts after a recent firearm kill in development.

Both survivor and killer must still live at forecast, so fast trades are
excluded. The killer's latest firearm hit must be fatal. A complete final
32-tick response bin falls strictly after the death. Compare with 32
ticks ending at the 8 Hz sample at or immediately before death. Direction
is toward the killer's fixed pre-death position. No hearing inferred.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    sound = np.load(OUT / "demosound-local.npz")
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    lag, victim, rifle, kill = np.load(OUT / "spraypast-local.npy").transpose(2, 0, 1)
    age = lag - 1
    live = pose[:, -1, :, 5] > 0
    eligible = live & (kill > 0) & (age >= 32) & (age <= 96) & sound["available"][:, None]
    opposing = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where(eligible[:, :, None] & live[:, None] & opposing)
    assert (victim[r, i] != j).all()
    delay = age[r, i]
    pre = 16 - (delay + 7) // 8
    source = pose[r, pre, i, :3]
    times = np.stack([pre-4, pre, pre*0+12, pre*0+16], axis=1)
    x = pose[r[:, None], times, j[:, None]]
    assert (x[..., 5] > 0).all()
    gap = np.linalg.norm(x[..., :3] - source[:, None], axis=2)
    approach = 2 * (gap[:, ::2] - gap[:, 1::2])
    speed = 2 * np.linalg.norm(x[:, ::2, :2] - x[:, 1::2, :2], axis=2)
    now = np.linalg.norm(pose[r, -1, i, :3] - x[:, -1, :3], axis=1)
    steps = sound["events"][..., 1, 0]
    count = steps[r, -1, j]
    # Latest full half-second ending strictly before death. Bin grids can
    # leave up to 31 ticks between this baseline and death.
    prior_count = steps[r, -2-delay//32, j]
    assert ((delay//32 + 1)*32 > delay).all()
    view = np.load(OUT / "pastview-local.npz")["possible"]
    y = np.load(OUT / "outcomes-local.npz")
    when, who = y["when"], y["who"]
    hurt = np.load(OUT / "hurttype-local.npy", mmap_mode="r")
    row = pd.DataFrame(dict(
        series=d.series.to_numpy()[r], scored=r < len(scored), side=j // 5, event=10*r+i,
        delay=delay, distance=gap[:, 1], now=now, pre=approach[:, 0], post=approach[:, 1],
        speed=speed[:, 0], post_speed=speed[:, 1], step=count > 0, steps=count, prior_steps=prior_count,
        killer_hp=pose[r, -1, i, 5], hp=x[:, -1, 5], seen=view[r, -1, i, j],
        see=view[r, -1, j, i], shot=rifle[r, i], stable=x[:, -1, 5] == x[:, 1, 5],
    ))
    for name, limit in [("trade", 128-delay), ("follow", 128)]:
        row[name] = (when[r, i] > 0) & (when[r, i] <= limit) & (who[r, i] == j)
        row[name+"_lost"] = (when[r, j] > 0) & (when[r, j] <= limit) & (who[r, j] == i)
        for label, a, b in [("dealt", j, i), ("taken", i, j)]:
            lag = hurt[r, a, b, 0]
            row[name+"_"+label] = (lag > 0) & (lag <= limit)
    row["accelerate"] = (row.post >= 50) & (row.post-row.pre >= 50)
    return row[(row.distance <= 1000) & (speed.max(1) < 500)]


def match(a, b, mode):
    def gap(key):
        return abs(a[key].to_numpy()[:, None] - b[key].to_numpy())

    scales = dict(distance=220, delay=16, speed=75, pre=60, killer_hp=45)
    if mode == "movement":
        scales.update(post=60, post_speed=60)
    if mode == "current":
        scales.update(now=140)
    diff = [gap(key)/value for key, value in scales.items()]
    valid = (np.maximum.reduce(diff) <= 1) & (gap("series") > 0) & (gap("side") == 0)
    if mode == "current":
        for key in ["seen", "see"]:
            valid &= a[key].to_numpy()[:, None] == b[key].to_numpy()
    ii, jj = np.where(valid)
    left, right = [], []
    for k in np.argsort(sum(diff)[ii, jj]):
        if ii[k] not in left and jj[k] not in right:
            left.append(ii[k])
            right.append(jj[k])
    return a.iloc[left], b.iloc[right]


def main():
    f = observations()
    rows = []
    for scope, g in dict(all=f, scored=f[f.scored], extra=f[~f.scored],
                         early=f[f.delay <= 64], stable=f[f.stable], new_step=f[f.prior_steps == 0]).items():
        a = g[g.accelerate & g.step]
        for mode, ref in dict(raw=g[~(g.accelerate & g.step)], matched=g[~(g.accelerate & g.step)],
                              current=g[~(g.accelerate & g.step)], step=g[g.step & ~g.accelerate],
                              movement=g[~g.step & g.accelerate]).items():
            p, q = (a, ref) if mode == "raw" else match(a, ref, mode)
            for label, z in [("rush", p), ("control", q)]:
                vals = z.drop(columns=["series", "event", "scored", "side"]).mean().to_dict()
                rows.append(dict(scope=scope, mode=mode, group=label, n=len(z), events=z.event.nunique(),
                                 series=z.series.nunique(), **vals))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rushtrade.csv", index=False)
    print(out[out.scope == "all"].round(3).to_string(index=False))
    print(out[out["mode"] == "matched"][["scope","group","n","trade","trade_lost","trade_dealt","trade_taken"]])


if __name__ == "__main__":
    main()
