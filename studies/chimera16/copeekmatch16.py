"""Shotdodge extension. Match other rivals' firing lanes to the listener.

Anchor gunfire is 32..63 ticks before cutoff. Cutoff controls can be
consequences of that event. Subset gaps are descriptive, not causal.
Footsteps use latest per half second and interpolated listener position.
"""

import numpy as np
import pandas as pd
from shotdodge16 import OUT, match, observations


def geometry(f):
    r, i, j = f[["row", "listener", "rival"]].to_numpy().T
    x = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    b = np.arange(10)[None, :]
    enemy = (b // 5 != i[:, None] // 5) & (b != j[:, None]) & (x[r, -1, :, 5] > 0)
    delta = x[r, -1, i, None, :3] - x[r, -1, :, :3]
    yaw = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))
    aim = abs((yaw - x[r, -1, :, 3] + 180) % 360 - 180)
    rev = abs((yaw - x[r, -1, i, None, 3]) % 360 - 180)
    distance = np.linalg.norm(delta, axis=2)
    view = np.load(OUT / "pastview-local.npz")["possible"]
    visible = view[r, -1, :, i]
    fine = np.load(OUT / "fineray-local.npy", mmap_mode="r")[r, :, i, 0].any(2)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    index = b * 5 + i[:, None] % 5
    rate = grid[r[:, None], index, 0].mean((3, 4)).max(2)
    torso = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1, :, i, 0]
    assert (grid[r[:, None], index, 0, 0, 0, 0][enemy] == torso[enemy]).all()
    f["count"] = enemy.sum(1)
    f["near"] = np.where(enemy, distance, 1800).min(1).clip(max=1800)
    f["aim_other"] = np.where(enemy, aim, 90).min(1).clip(max=90)
    f["aim_self"] = np.where(enemy, rev, 90).min(1).clip(max=90)
    f["visible"] = (enemy & visible).any(1)
    f["see"] = (enemy & view[r, -1, i]).any(1)
    f["fine"] = (enemy & fine).any(1)
    f["grid"] = (enemy * rate).max(1)
    f["aligned"] = (enemy & (aim <= 15) & (visible | fine | (rate >= 0.25))).any(1)
    f["open"] = f.visible | f.fine | (f.grid >= 0.25)
    gun = np.load(OUT / "fireclock-local.npz")["counts"]
    f["cluster"] = (enemy & (gun[r, -2] > 0)).any(1)
    f["recent"] = (enemy & (gun[r, -1] > 0)).any(1)
    sound = np.load(OUT / "demosound-local.npz")
    f["available"] = sound["available"][r]
    step = sound["events"][r, -2:, :, 1]
    delay = step[..., 1].astype(int) + np.array([32, 0])[None, :, None]
    t = 16 - delay // 8
    src = x[r[:, None, None], t, i[:, None, None], :3]
    old = x[r[:, None, None], t - 1, i[:, None, None], :3]
    listener = src + (old - src) * (delay[..., None] % 8) / 8
    inside = (step[..., 0] > 0) & (np.linalg.norm(listener - step[..., 3:], axis=3) <= step[..., 2])
    f["step"] = (inside & enemy[:, None]).any((1, 2))
    f["quiet"] = ~(f.step | f.cluster | f.recent)
    return f


def main():
    f = geometry(observations())
    rows = []
    geom = dict(near=450, aim_other=45, aim_self=60, grid=0.51)
    strata = ["visible", "see", "fine", "aligned"]
    for label, g in [("all", f), ("scored", f[f.scored]), ("extra", f[~f.scored])]:
        for name, sub, extra, keys in [
            ("baseline", g, None, []),
            ("visible", g, None, ["visible", "see"]),
            ("lanes", g, geom, strata),
            ("cues", g[g.available], None, ["cluster", "recent", "step"]),
            ("both", g[g.available], geom, strata + ["cluster", "recent", "step"]),
            ("live", g[g.available & g.survives], geom, strata + ["cluster", "recent", "step"]),
            ("clean", g[g.available & g.survives & g.clean & g.quiet], geom, strata),
        ]:
            a, b = match(sub, extra, keys)
            if not len(a):
                continue
            diff = a.different_first.mean() - b.different_first.mean()
            inf = pd.concat(
                [a.different_first - a.different_first.mean(), b.different_first.mean() - b.different_first]
            )
            se = np.linalg.norm(inf.groupby(pd.concat([a.series, b.series])).sum()) / len(a)
            row = dict(split=label, mode=name, pairs=len(a), difference=diff, fixed_match_se=se)
            for key in [
                "different_first",
                "first",
                "anyhit",
                "visible",
                "fine",
                "grid",
                "aligned",
                "near",
                "cluster",
                "recent",
                "step",
                "survives",
                "count",
            ]:
                row["fire_" + key] = a[key].mean()
                row["quiet_" + key] = b[key].mean()
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "copeekmatch.csv", index=False)
    print(out.iloc[:, :9].round(4).to_string(index=False))
    print(out.iloc[:3, 11:].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
