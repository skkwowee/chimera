"""Within-context associations of relative team activity and conditional direction."""

import numpy as np
import pandas as pd
from candidate15 import construct
from swing15 import DEST, load_forecasts


def main():
    from features14 import ROOT

    d, y, m = load_forecasts()
    ref = m["candidate"]
    pred = construct(ref)["both"]
    valid = np.isin(y, [0, 2])
    d = d.loc[valid].copy()
    h = np.load(ROOT / "history.npy", mmap_mode="r")[valid, -1]
    p = np.load(DEST / "players-equal.npy")[valid]
    alive = (h[:, :, 5] > 0).reshape(-1, 2, 5)
    counts = alive.sum(2)
    assert (counts > 0).all()
    d["t"], d["ct"] = counts.T
    d["phase"] = h[:, 0, 13]
    d["time"] = d.seconds // 30
    d["up"] = (y[valid] == 2).astype(float)
    d["base"] = d.up - ref["direction"][valid, 1]
    d["new"] = d.up - pred[valid, 2] / pred[valid][:, [0, 2]].sum(1)
    rows = []
    for j, action in enumerate(["move", "turn", "area", "crouch", "walk"]):
        team = (p[:, :, j].reshape(-1, 2, 5) * alive).sum(2) / counts
        d["difference"] = team[:, 0] - team[:, 1]
        keys = ["series", "demo", "map", "t", "ct", "phase", "time"]
        part = d[d.groupby(keys).series.transform("size") >= 4].copy()
        part["high"] = part.difference > part.groupby(keys).difference.transform("median")
        groups = part.groupby(keys + ["high"])[["difference", "up", "base", "new"]].mean().unstack("high").dropna()
        gaps = groups.xs(True, axis=1, level=-1) - groups.xs(False, axis=1, level=-1)
        avg = gaps.groupby(level=0).mean()
        assert (avg.difference > 0).all()
        for subset, sel in [
            ("all", avg),
            ("excluding_nuke", gaps[gaps.index.get_level_values("map") != "nuke"].groupby(level=0).mean()),
        ]:
            rows.append(
                dict(
                    action=action,
                    subset=subset,
                    series=len(sel),
                    forecast_gap=sel.difference.mean(),
                    direction_gap=sel.up.mean(),
                    positive=int((sel.up > 0).sum()),
                    base_residual=sel.base.mean(),
                    new_residual=sel.new.mean(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "sideactivity.csv", index=False)
    print(len(groups), len(part), table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
