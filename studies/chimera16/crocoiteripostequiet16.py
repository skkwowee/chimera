"""Stratify on observed actions through the landmark, never later.
A quiet board excludes new shot and damage packets from all survivors."""

import numpy as np
import pandas as pd
from crocoitebearingnet16 import degrees, events
from crocoiteripostecompare16 import FILE, OUT, development, get, project, sample, score, truth, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    count = events(z)
    with np.load(FILE) as f:
        for h in (16, 32):
            b = get(f, h)
            s = b["s"]
            k = np.searchsorted(z["hs"], h)
            j = np.searchsorted(z["off"], h)
            x = z["x"][s, j]
            pre = z["x"][s, 4]
            live = x[:, :, 5] > 0
            clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]

            def pulse(key, clock=clock, live=live, h=h):
                return (count(key, 0, h, clock) > 0) & live

            shot = pulse("shot")
            step = pulse("step")
            hurt = pulse("take") | pulse("give")
            quiet = ~(shot | hurt).any(1)
            view = z["view"][s, k]
            recent = (view & ~z["view"][s, 3]).any((1, 2))
            seen = view & (degrees(x) <= 45) & (x[:, :, 14, None] <= 0)
            stale = x.copy()
            stale[:, :, 3:5] = pre[:, :, 3:5]
            entered = (seen & (degrees(stale) > 45)).any((1, 2))
            masks = dict(
                quiet=quiet,
                foot=quiet & step.any(1),
                still=quiet & ~step.any(1),
                fire=shot.any(1) & ~hurt.any(1),
                hurt=hurt.any(1),
                opened=recent & quiet,
                turn=entered,
                quietturn=quiet & entered,
            )
            print(h, [(k, v.sum()) for k, v in masks.items()])
            ids, r = np.unique(z["r"][s], return_inverse=True)
            groups = units(dict(r=ids), r, masks)
            y = truth(b)
            for split in ("strict", "teams", "maps"):
                costs = {}
                for mode in ("hold", "full", "frozen"):
                    pred = project(b[split + "_" + mode].astype(float), b["feed"])
                    costs[mode] = np.c_[
                        ((pred["edge"] - y["edge"]) ** 2).sum(1),
                        ((pred["path"] - y["path"]) ** 2).sum(1),
                        (pred["trade"] - y["trade"]) ** 2,
                    ]
                score(rows, d, groups, split, "quiet" + str(h), costs, ["edge", "path", "trade"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteripostequiet.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
