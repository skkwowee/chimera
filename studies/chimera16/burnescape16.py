"""Recent radial movement relative to active enemy fire and subsequent HP damage.

Use the initial burn point, not evolving flame cells. Only require the
target alive. Future fire damage is attributed to that same thrower.
Recent HP loss is any source; it need not have been caused by the fire.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from scipy.optimize import linear_sum_assignment


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[:n]
    burn = np.load(OUT / "burnstate-local.npy", mmap_mode="r")[:n]
    types = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:n]
    side = np.arange(10) // 5
    r, i, j = np.where((burn[:, :, None, 2] > 0) & (pose[:, -1, None, :, 5] > 0) & (side[:, None] != side))
    assert len(r) == 20445
    origin = burn[r, i, 3:]
    age = burn[r, i, 2] - 1
    history = pose[r, -5:, j]
    dist = np.linalg.norm(history[:, :, :3] - origin[:, None, :], axis=2)
    now = dist[:, -1]
    height = abs(history[:, -1, 2] - origin[:, 2])
    recent = history[:, 0, 5] > history[:, -1, 5]
    lag = types[r, i, j, 2]
    hits = (lag > 0) & (lag <= 128)
    early = (lag > 0) & (lag <= 32)
    assert hits.sum() == 167
    rows = []
    for frames in (1, 2, 4):
        speed = (now - dist[:, -frames - 1]) * 8 / frames
        move = np.linalg.norm(history[:, -1, :3] - history[:, -frames - 1, :3], axis=1) * 8 / frames
        valid = (age >= frames * 8) & (history[:, -frames - 1, 5] > 0) & (move < 500)
        for zone, radius in dict(
            near=now < 175, mid=(now >= 175) & (now < 350), close=(now < 350) & (height <= 80), far=now >= 350
        ).items():
            for scope, mask in dict(
                all=valid, clean=valid & ~recent, injured=valid & recent, young=valid & (age < 128), any_age=move < 500
            ).items():
                use = mask & radius
                groups = dict(away=use & (speed >= 40), toward=use & (speed <= -40), flat=use & (abs(speed) < 40))
                if zone == "close" and scope == "all":
                    # Match on distance at cutoff, age, vertical separation,
                    # scalar displacement speed, and preceding HP loss.
                    a = np.flatnonzero(groups["away"])
                    b = np.flatnonzero(groups["toward"])
                    z = np.c_[now / 40, age / 64, height / 40, move / 80, recent * 2]
                    gap = abs(z[a, None] - z[b])
                    ok = (gap <= 1).all(2)
                    u, v = linear_sum_assignment(np.where(ok, (gap**2).sum(2), 1e6))
                    good = ok[u, v]
                    groups["matched_away"] = np.isin(np.arange(len(r)), a[u[good]])
                    groups["matched_toward"] = np.isin(np.arange(len(r)), b[v[good]])
                for label, k in groups.items():
                    if not k.any():
                        continue
                    rows.append(
                        dict(
                            ms=frames * 125,
                            zone=zone,
                            scope=scope,
                            direction=label,
                            pairs=k.sum(),
                            windows=np.unique(r[k]).size,
                            series=dev.series.iloc[r[k]].nunique(),
                            age=age[k].mean() / 64,
                            distance=now[k].mean(),
                            height=height[k].mean(),
                            radial=speed[k].mean(),
                            moving=move[k].mean(),
                            recent_hp_loss=recent[k].mean(),
                            hit_half=early[k].sum(),
                            rate_half=early[k].mean(),
                            hit_two=hits[k].sum(),
                            rate_two=hits[k].mean(),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "burnescape.csv", index=False)
    print(
        table[
            ((table.ms == 250) & table.scope.isin(["all", "clean", "injured"]) & (table.zone != "far"))
            | table.direction.str.startswith("matched")
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
