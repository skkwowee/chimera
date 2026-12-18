"""Next interaction among players facing a potential opening, selected at cutoff."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from mutual16 import targets
from mutualmotionscore16 import main as evaluate
from mutualscore16 import direction


def main():
    evaluate("holdlead", ("motion", "control", "forward"))
    n = len(load_forecasts()[0])
    h = development()[1][:n]
    y = targets()[:n]
    live = h[:, -1, :, 5] > 0
    valid = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    rays = np.load(OUT / "fineray-local.npy", mmap_mode="r")[:n, :, :, 0]
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, -1].any(3)
    opening = valid & blocked & rays.any(3)
    pos = h[:n, -1, :, :3]
    rel = pos[:, None] - pos[:, :, None]
    yaw = np.rad2deg(np.arctan2(rel[..., 1], rel[..., 0]))
    aimed = opening & (abs((yaw - h[:n, -1, :, None, 3] + 180) % 360 - 180) <= 10)
    shot = np.load(OUT / "fireclock-local.npz")["age"][:n] >= 0
    rows = []
    for split in ("teams", "maps"):
        pred = dict(np.load(OUT / f"holdlead-{split}-local.npz"))
        for group, m in dict(
            blocked=opening, aimed=aimed, fired=aimed & shot[:, None, :], silent=aimed & ~shot[:, None, :]
        ).items():
            use = m.any(2)
            for k, p in pred.items():
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        group=group,
                        players=use.sum(),
                        active=(1 - y[use, 10]).sum(),
                        brier=((p[use] - y[use]) ** 2).sum(1).mean(),
                        direction_brier=((direction(p)[use] - direction(y)[use]) ** 2).sum(1).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "holdsubset.csv", index=False)


if __name__ == "__main__":
    main()
