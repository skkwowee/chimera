"""Divergent bearings to the victim and opening killer. Measure
physical yaw first. The state of the fight does not identify causation."""

import numpy as np
import pandas as pd
from crocoiteeuclasechoice16 import wrap
from crocoitehambergitescore16 import FILE, OUT, development, sample


def angle(eye, target):
    diff = target[:, :3] - eye[:, :3]
    return np.sin(np.arctan2(diff[:, 1], diff[:, 0]) - np.deg2rad(eye[:, 3]))


def conflict(z, a):
    i = a["s"][a["q"]]
    u = a["u"]
    eye = z["x"][i, 8, u]
    now = angle(eye, z["x"][i, 8, a["killer"]])
    killer = angle(eye, z["x"][i, 3, a["killer"]])
    dead = angle(eye, z["x"][i, 3, a["dead"]])
    slow = abs(wrap(eye[:, 3] - z["x"][i, 6, u, 3])) < 5
    side = (killer < 0).astype(int)
    oppose = (killer * dead < 0) & ~a["same"]
    strong = oppose & (abs(killer) > 0.25) & (abs(dead) > 0.25)
    masks = dict(
        oppose=oppose,
        lateral=strong,
        steady=strong & slow & ~a["own"],
        unseen=strong & ~a["told"],
        stable=strong & slow & ~a["told"] & (now * killer > 0),
    )
    return masks, side


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        masks, j = conflict(z, a)
        q = a["q"]
        series = d.iloc[z["r"][a["s"]]].groupby("series").ngroup().to_numpy()[q]
        n = series.max() + 1
        draws = np.random.default_rng(727).multinomial(n, np.ones(n) / n, size=5000)
        for scope, mask in masks.items():
            i = np.flatnonzero(mask)
            values = dict(real=a["y"])
            for split in ("strict", "teams", "maps"):
                for k in ("base", "shot", "killer", "own", "team", "dead", "both", "bothshot", "death"):
                    values[split + "_" + k] = a[split + "_" + k]
            w = draws[:, series[i]]
            for mode, p in values.items():
                k = p[i, j[i], 3].astype(float)
                v = p[i, 1 - j[i], 3].astype(float)
                stat = w @ (k - v) / w.sum(1)
                rows.append(
                    dict(
                        scope=scope,
                        mode=mode,
                        n=len(i),
                        series=len(np.unique(series[i])),
                        killer=k.mean(),
                        victim=v.mean(),
                        gap=(k - v).mean(),
                        low=np.quantile(stat, 0.025),
                        high=np.quantile(stat, 0.975),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergiteconflict.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
