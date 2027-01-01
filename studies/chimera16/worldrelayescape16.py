"""Static escape corridors at first kill. Development-only spectator estimates."""

from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, clear, rtcore_scene
from worldpreaim16 import fit
from worldrelayland16 import OUT, degrees, rays, read, run


def evaluate(clock, d, lead, i, pose, helpers, others, sight, death, trader, log, series, sample):
    if clock:
        return
    z = read()
    src = d.source_row.to_numpy()
    ix = np.searchsorted(z["off"], 8 + lead, side="right") - 1
    h = z["off"][ix]
    n = len(d)
    t = np.arange(n)
    assert (h <= 8 + lead).all() and helpers.any(1).all()
    origin = pose[t, i, :3]
    velocity = (origin[:, :2] - z["x"][src, ix - 1, i, :2]) * 64 / (h - z["off"][ix - 1])[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    angles = np.arange(8) * np.pi / 4
    unit = np.c_[np.cos(angles), np.sin(angles), np.zeros(8)]
    proposed = origin[:, None] + 80 * unit
    valid = np.ones((n, 8), bool)
    for name, r in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        start = np.repeat(origin[r], 8, axis=0)
        stop = proposed[r].reshape(-1, 3)
        side = np.tile(unit[:, [1, 0, 2]] * [1, -1, 0], (len(r), 1))
        for width in [-12, 0, 12]:
            for height in [18, 46]:
                offset = width * side + [0, 0, height]
                valid[r] &= clear(scene, start + offset, stop + offset).reshape(-1, 8)
        for feet in [stop, (start + stop) / 2]:
            valid[r] &= ~clear(scene, feet + [0, 0, 18], feet - [0, 0, 24]).reshape(-1, 8)
        del mesh, scene, tri
    # Every candidate uses the same observation time, smoke and helper poses.
    row, col = np.where(valid)
    moved = pose[row].copy()
    local = np.arange(len(row))
    moved[local, i[row], :3] = proposed[row, col]
    seconds = (z["tick"][src] + h - z["start"][src]) / 64
    wall, smoke = rays(d.iloc[row].reset_index(drop=True), moved, seconds[row])
    exposed = wall[local, :, i[row]] & ~smoke[local, :, i[row]] & helpers[row] & (moved[:, :, 14] < 0.1)
    seen = np.zeros((n, 8))
    seen[row, col] = exposed.any(1)
    aimed = np.zeros_like(seen)
    aimed[row, col] = (exposed * np.exp(-degrees(moved)[local, :, i[row]] / 16)).max(1)
    count = valid.sum(1)
    current = sight[t, :, i] & helpers
    aim = np.exp(-degrees(pose) / 16)
    focus = aim[t, :, i] * helpers
    near = np.exp(-np.linalg.norm(pose[:, :, :3] - origin[:, None], axis=-1) / 600) * helpers
    event = trader.any(1)
    assert event.sum() == 721
    print("directions", np.bincount(count), "current", current.any(1).sum(), flush=True)
    base = np.c_[
        np.ones(n),
        i < 5,
        lead / 64,
        helpers.sum(1) / 4,
        others.sum(1) / 4,
        pose[t, i, 5] / 100,
        pose[t, i, 7] / 5000,
        speed / 250,
        count / 8,
        count == 0,
        near.max(1),
        near.sum(1),
        focus.max(1),
        current.sum(1),
        current.any(1),
        (focus * current).max(1),
        (near * current).max(1),
        (aim[t, i, :] * sight[t, i, :] * helpers).max(1),
    ]

    def coverage(weights):
        den = (weights * valid).sum(1).clip(min=1e-8)
        return np.c_[(weights * seen).sum(1) / den, (weights * aimed).sum(1) / den]

    radial = np.c_[coverage(np.ones_like(seen)), (seen.sum(1) == count) & (count > 0), seen.any(1), aimed.max(1)]
    direction = velocity @ unit[:, :2].T / speed[:, None].clip(min=50)
    designs = {"base": base, "radial": np.c_[base, radial]}
    for name, k in [("forward", 0), ("reverse", 4), ("rotate", 2)]:
        weight = np.exp(2 * np.roll(direction, k, axis=1))
        designs[name] = np.c_[base, radial, coverage(weight)]
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    names = d.pair.str.split("|", regex=False)
    rows = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for k in np.unique(fold):
            te = fold == k
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        pred = {
            name: fit(x, event.astype(float), None, series, masks=masks, sample_weight=wt)
            for name, x in designs.items()
        }
        for scope, sel in [("all", np.ones(n, bool)), ("hidden", ~current.any(1)), ("exposed", current.any(1))]:
            weight = wt * sel

            def boot(value, weight=weight):
                return np.bincount(series, weights=weight * value)[sample].sum(1)

            for name, p in pred.items():
                loss = (p - event) ** 2
                diff = loss - (pred["base"] - event) ** 2
                lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        n=sel.sum(),
                        events=event[sel].sum(),
                        blocked=(sel & (count == 0)).sum(),
                        brier=np.average(loss, weights=weight),
                        delta=np.average(diff, weights=weight),
                        low=lo,
                        high=hi,
                    )
                )
    out = pd.DataFrame(rows)
    print(out.query("scope=='all' or split=='series'").to_string(index=False))
    out.to_csv(OUT / "worldrelayescape16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(evaluate)
