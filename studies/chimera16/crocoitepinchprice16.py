"""Evaluate actor and pooled path combinations at fixed win prices."""

import numpy as np
import pandas as pd
from crocoitepinchmix16 import combine
from crocoitepinchscore16 import FILE, OUT, PRIOR, decode, development, errors, plan, project, sample, score, truth
from crocoitepinchtime16 import FILE as TIME
from crocoitepinchvalue16 import FILE as TABLE
from crocoitepinchvalue16 import price


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as old, np.load(TIME) as t, np.load(TABLE) as a:
        for b in (old, t, a):
            np.testing.assert_array_equal(f["s"], b["s"])
        groups = plan(z, f)
        y = truth(f)
        win = a["y"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k: project(t[key + k].astype(float), f["feed"]) for k in ("delay", "board", "combined")}
            pred["full"] = project(f[key + "full"].astype(float), f["feed"])
            score(rows, d, groups, split, "timing", {k: errors(y, v) for k, v in pred.items()}, list(y), "full")
            prior = decode(old[key + "both"].astype(float))
            choices = {}
            for mode, v in pred.items():
                for k, p in combine(prior, v["path"]).items():
                    if k == "old":
                        continue
                    if k in ("halfstart", "halfside", "mean", "quarter", "new") or mode == "combined":
                        choices[mode + k] = p
            choices["prior"] = prior
            costs = {}
            for k, p in choices.items():
                odds = price(a[split], p, a["illegal"])
                costs[k] = np.c_[
                    ((p - y["path"]) ** 2).sum(1), (odds - win) ** 2, -np.log(np.where(win, odds, 1 - odds).clip(1e-9))
                ]
            score(
                rows,
                d,
                {k: groups[k] for k in ("all", "first")},
                split,
                "price",
                costs,
                ["path", "win", "log"],
                "prior",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
