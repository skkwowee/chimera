"""Prior enemy shot versus blocked opposing step across development pulse pairs.

Select nearest other enemy alive at step onset who fired in ticks -32..-1.
Use that player's location at onset as proxy for shot origin. Freeze yaw
bearings at onset. Compare to a live rival who did not fire in those ticks
at the same step. Match on yaw geometry, distance and prior half-second
orientation change. Observer and step source survive through cutoff.
Pairs may share windows. No evidence of receipt or deliberate priority.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    core = np.load(OUT / "pulsefeatures-local.npz")["core"]
    r, e = np.where(core[..., 2] > 0)
    i = e // 5
    j = 5 * (1 - i // 5) + e % 5
    lag = (128 * core[r, e, 4]).astype(int)
    assert (lag > 32).all()
    fire = np.load(OUT / "pulsefine-local.npy", mmap_mode="r")[r, j]
    slots = np.arange(10)
    rival = (slots // 5 == j[:, None] // 5) & (slots != j[:, None])
    prior = fire[:, :, :4].any(2)
    idx = (rival & prior).any(1)
    r, i, j, lag, fire, rival, prior = [w[idx] for w in (r, i, j, lag, fire, rival, prior)]
    row = np.arange(len(r))
    pose = np.empty((len(r), 10, 4))
    yaw = np.empty((len(r), 4))
    step = np.empty((len(r), 3))
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        a = np.flatnonzero(np.isin(r, ix))
        if not len(a):
            continue
        q = np.searchsorted(ix, r[a])
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            p = z["pose"]
            pose[a] = p[q, j[a], 1, :, :4]
            yaw[a] = p[q, j[a], :, i[a], 4]
            onset = z["onset"][q, j[a]]
            np.testing.assert_array_equal(onset[:, 0], lag[a])
            step[a] = onset[:, 2:]
    rival &= pose[:, :, 0] > 0
    actual = rival & prior
    ok = actual.any(1)
    loc = pose[:, :, 1:].copy()
    loc[row, j] = step
    delta = loc - loc[row, i, None]
    distance = np.linalg.norm(delta, axis=2)
    heading = np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0]))

    def gap(a, b):
        return abs((a - b + 180) % 360 - 180)

    err = gap(heading[:, :, None], yaw[:, None, :])
    pre = err[:, :, 0] - err[:, :, 1]
    post = err[:, :, 1] - err[:, :, 3]
    initial = err[:, :, 1]
    shooter = np.where(actual, distance, np.inf).argmin(1)
    sep = gap(heading, heading[row, j, None])
    apart = ok & (sep[row, shooter] >= 45)

    def diff(v):
        return abs(v - v[row, shooter, None])

    angle = diff(initial)
    trend = diff(pre)
    ratio = diff(np.log(distance.clip(min=1)))
    choices = rival & ~prior & (sep >= 45) & (gap(heading, heading[row, shooter, None]) >= 30)
    choices &= (angle <= 30) & (trend <= 15) & (ratio <= np.log(2))
    control = np.where(choices, angle / 30 + trend / 15 + ratio / np.log(2), np.inf).argmin(1)
    matched = apart & choices.any(1)
    balanced = apart & (angle[row, j] <= 30) & (trend[row, j] <= 15) & (ratio[row, j] <= np.log(2))
    quiet = ~fire[row, i].any(1) & ~fire[row, j].any(1)
    rows = []
    for name, g in [
        ("all", ok),
        ("apart", apart),
        ("balanced", balanced),
        ("matched", matched),
        ("matched_quiet", matched & quiet),
    ]:
        targets = [("shooter", shooter), ("step", j)]
        if name.startswith("matched"):
            targets.append(("nonfiring", control))
        for split, base in [("pooled", r >= 0), ("scored", r < n), ("extra", r >= n)]:
            m = g & base
            if not m.any():
                continue
            for label, target in targets:
                ids = row[m], target[m]
                v = post[ids]
                u = pre[ids]
                rows.append(
                    dict(
                        scope=name,
                        split=split,
                        target=label,
                        pairs=m.sum(),
                        windows=np.unique(r[m]).size,
                        angle=initial[ids].mean(),
                        distance=distance[ids].mean(),
                        pre=u.mean(),
                        post=v.mean(),
                        net=(v - u).mean(),
                        toward=(v >= 15).mean(),
                        away=(v <= -15).mean(),
                        toward_count=(v >= 15).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cuepriority.csv", index=False, float_format="%.6f")
    print(df[(df.split == "pooled") | (df.scope == "matched")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
