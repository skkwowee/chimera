"""Second seed with a live-teammate rotation. Preserve the teammate
set for the primary control. Compare matched global and local variants."""

import numpy as np
import pandas as pd
from crocoitepinchmix16 import combine
from crocoitepinchpool16 import FILE as ORIGINAL
from crocoitepinchrep16 import FILE
from crocoitepinchscore16 import (
    OUT,
    PRIOR,
    decode,
    development,
    errors,
    first,
    plan,
    project,
    sample,
    score,
    truth,
    units,
)
from crocoitepinchtime16 import FILE as BOARD
from crocoitepinchvalue16 import FILE as TABLE
from crocoitepinchvalue16 import price


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(ORIGINAL) as base,
        np.load(PRIOR) as old,
        np.load(BOARD) as board,
        np.load(TABLE) as a,
    ):
        for b in (old, base, a, board):
            np.testing.assert_array_equal(f["s"], b["s"])
        s = f["s"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        t = z["t"][s]
        initial = np.zeros(len(s), bool)
        initial[first(r, t, s >= 0, s * 0)] = True
        thin = a["thin"]
        groups = plan(z, f) | units(
            dict(r=ids), r, dict(after=~initial, late=thin <= 2, deep=thin >= 3, alone=thin == 1)
        )
        y = truth(f)
        win = a["y"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            models = {}
            for mode in ("global", "local", "wrong"):
                models[mode] = f[key + mode].astype(float)
                models["first" + mode] = base[key + mode].astype(float)
            models["both"] = (models["local"] + models["firstlocal"]) / 2
            models["board"] = board[key + "board"].astype(float)
            pred = {k: project(v, f["feed"]) for k, v in models.items()}
            score(
                rows,
                d,
                {k: groups[k] for k in ("all", "overlap", "no_line")},
                split,
                "seed",
                {k: errors(y, v) for k, v in pred.items()},
                list(y),
                "local",
            )
            prior = decode(old[key + "both"].astype(float))
            choices = {"prior": prior}
            for mode in ("local", "both", "board", "global", "wrong"):
                data = combine(prior, pred[mode]["path"])
                for k in ("mean", "halfstart"):
                    choices[mode + k] = data[k]
            costs = {}
            for k, p in choices.items():
                odds = price(a[split], p, a["illegal"])
                costs[k] = np.c_[((p - y["path"]) ** 2).sum(1), (odds - win) ** 2]
            score(rows, d, groups, split, "price", costs, ["path", "win"], "prior")
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchverify.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
