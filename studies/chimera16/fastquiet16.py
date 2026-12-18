"""Hidden steps vs fast silent movement on the same development time grid.

Exactly one recorded footstep 0..7 ticks before the anchor vs no step
in the same 32-tick bin or next bin. Skip the straddling 125 ms interval.
Four static rays must be blocked at the anchor. Reception is unknown.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    sound = np.load(OUT / "demosound-local.npz")
    events = sound["events"]
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    active = events[:, 5, :, 1]
    step = (active[..., 0] == 1) & (active[..., 1] < 8)
    quiet = ~events[:, 5:7, :, 1, 0].any(1)
    live = (pos[:, 3:13, :, 5] > 0).all(1)
    speed = np.linalg.norm(np.diff(pos[:, 3:13, :, :2], axis=1), axis=3) * 8
    ok = live & (speed.max(1) < 500) & sound["available"][:, None]
    source = ok & (step | quiet) & (speed[:, 4] >= 100)
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where(rival & source[:, None] & ok[:, :, None] & ~sight[:, -3].any(-1))
    gap = pos[r, 8, j, :3] - pos[r, 8, i, :3]
    dist = np.linalg.norm(gap, axis=1)
    lag = active[r, j, 1]
    listener = pos[r, 8, i, :3] + (pos[r, 7, i, :3] - pos[r, 8, i, :3]) * (lag[:, None] / 8)
    reach = np.linalg.norm(active[r, j, 3:] - listener, axis=1) <= active[r, j, 2]
    valid = (dist <= 1100) & (quiet[r, j] | reach)
    theta = np.rad2deg(np.arctan2(gap[:, 1], gap[:, 0]))
    err = abs((pos[r, 3:13, i, 3] - theta[:, None] + 180) % 360 - 180)
    s, v = speed[r, :, j], speed[r, :, i]
    stable = ~fire[r, :, i].any(1) & ~fire[r, :, j].any(1)
    stable &= (pos[r, 3, i, 5] == pos[r, 12, i, 5]) & (pos[r, 3, j, 5] == pos[r, 12, j, 5])
    frame = pd.DataFrame(
        dict(
            series=d.series.to_numpy()[r],
            scored=r < len(scored),
            side=i // 5,
            event=10 * r + i,
            step=step[r, j],
            wait=lag * 1000 / 64,
            distance=dist,
            angle=err[:, 4],
            stable=stable,
            old=s[:, :2].mean(1),
            recent=s[:, 2:4].mean(1),
            current=s[:, 4],
            early=v[:, :2].mean(1),
            last=v[:, 2:4].mean(1),
            before=err[:, 0] - err[:, 4],
            fresh=~events[r, 4, j, 1, 0].astype(bool),
        )
    )
    for k in [2, 4]:
        frame[f"turn{k}"] = err[:, 5] - err[:, 5 + k]
        frame[f"prior{k}"] = err[:, 4 - k] - err[:, 4]
        frame[f"brake{k}"] = v[:, 4 - k : 4].mean(1) - v[:, 5 : 5 + k].mean(1)
    return frame[valid].reset_index(drop=True)


def compare(f, strict):
    cols = dict(distance=240, angle=25, old=75, recent=60, current=45, early=65, last=55, before=20)
    if strict:
        cols.update(old=40, recent=25, current=12)
    a, b = f[f.step], f[~f.step]
    scale = np.array(list(cols.values()))
    x, y = [z[list(cols)].to_numpy() / scale for z in (a, b)]
    tree = cKDTree(y)
    pairs = cKDTree(x).sparse_distance_matrix(tree, 1, p=np.inf, output_type="ndarray")
    i, j = pairs["i"], pairs["j"]
    keep = (a.series.to_numpy()[i] != b.series.to_numpy()[j]) & (a.side.to_numpy()[i] == b.side.to_numpy()[j])
    i, j = i[keep], j[keep]
    order = np.argsort(np.square(x[i] - y[j]).sum(1))
    left, right = a.event.to_numpy(), b.event.to_numpy()
    seen, take = set(), []
    for k in order:
        u, v = left[i[k]], right[j[k]]
        if u not in seen and v not in seen:
            seen.update((u, v))
            take.append(k)
    return a.iloc[i[take]], b.iloc[j[take]]


def main():
    f = observations()
    rows = []
    print(f.step.value_counts())
    for scope, sub in dict(
        all=f,
        strict=f,
        scored=f[f.scored],
        extra=f[~f.scored],
        stable=f[f.stable],
        moving=f[f.last >= 80],
        fresh=f[f.fresh],
    ).items():
        a, b = compare(sub, scope == "strict")
        for k in (2, 4):
            row = dict(scope=scope, span_ms=k * 125, pairs=len(a), wait_ms=a.wait.mean())
            for label, g in [("step", a), ("silent", b)]:
                for name in ["old", "recent", "current", "early", "last", "angle", "distance"]:
                    row[label + "_" + name] = g[name].mean()
                for name in ["turn", "prior", "brake"]:
                    row[label + "_" + name] = g[name + str(k)].mean()
                row[label + "_gain"] = row[label + "_turn"] - row[label + "_prior"]
            for key in ["gain", "brake"]:
                row[key + "_diff"] = row["step_" + key] - row["silent_" + key]
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fastquiet.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
