"""Descriptive within-context associations between predicted player activity and change."""

import numpy as np
import pandas as pd
from compare15 import data
from swing15 import DEST


def main():
    from features14 import ROOT

    frame, y, base, valid = data()
    d = frame.copy()
    h = np.load(ROOT / "history.npy", mmap_mode="r")[valid, -1]
    alive = h[:, :, 5] > 0
    d["t"] = alive[:, :5].sum(1)
    d["ct"] = alive[:, 5:].sum(1)
    d["phase"] = h[:, 0, 13]
    d["time"] = d.seconds // 20
    routes = np.load("outputs/chimera13/routes.npy", mmap_mode="r")[: len(valid)][valid, -1, :, 2] * 1500
    d["route"] = (np.where(alive, routes, np.inf).min(1) // 250).astype(int)
    d["change"] = y
    d["residual"] = y - base
    p = np.load(DEST / "players-equal.npy")[valid]
    assert p.shape == (*alive.shape, 5)
    rows = []
    for j, name in enumerate(["move", "turn", "area", "crouch", "walk"]):
        d["forecast"] = (p[:, :, j] * alive).sum(1) / alive.sum(1)
        for route in [False, True]:
            keys = ["series", "demo", "t", "ct", "phase", "time"] + (["route"] if route else [])
            groups = d.groupby(keys)
            part = d[groups.series.transform("size") >= 4].copy()
            part["high"] = part.forecast > part.groupby(keys).forecast.transform("median")
            records = part.groupby(keys + ["high"])[["forecast", "change", "residual"]].mean().unstack("high").dropna()
            gap = records.xs(True, level=-1, axis=1) - records.xs(False, level=-1, axis=1)
            avg = gap.groupby(level=0).mean()
            assert len(avg) == 16 and (avg.forecast > 0).all()
            rows.append(
                dict(
                    action=name,
                    route=route,
                    strata=len(records),
                    series=len(avg),
                    forecast_difference=avg.forecast.mean(),
                    change_difference=avg.change.mean(),
                    positive=int((avg.change > 0).sum()),
                    residual_difference=avg.residual.mean(),
                    residual_positive=int((avg.residual > 0).sum()),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "association.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
