"""Reconcile rival-only differential with individual joint forecasts.
Compare paired forecasts with scrambled and lagged live equipment."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import NAMES, measures
from crocoiteeuclaseonsetvalue16 import (
    FILE,
    GRID,
    GUN,
    NET,
    OUT,
    allocate,
    development,
    forecasts,
    pack,
    sample,
    score,
    units,
)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(GUN) as g:
        meta = dict(r=z["r"][a["s"]])
        q = a["q"]
        plan = units(meta, q, dict(all=q >= 0))
        people = units(meta, b["q"], dict(all=b["q"] >= 0))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = forecasts(a, f, g, key)
            pp = {k: pack(a, pred[k][:, 0]) for k in ("combined", "own", "enemy", "noshot", "wrong", "past")}
            pp["route"] = allocate(a["hp"], pp["combined"], pp["enemy"])
            pp["avg"] = (pp["combined"] + pp["enemy"]) / 2
            cost = {k: measures(a["actual"], v, a["project"], a[key + "combat"], a["win"]) for k, v in pp.items()}
            score(rows, d, plan, split, "team", cost, NAMES, "combined")
            score(
                rows,
                d,
                people,
                split,
                "actor",
                {k: (pred[k] - b["y"][:, [2, 1, 0]]) ** 2 for k in pred},
                ["fraction", "dead", "kill"],
                "combined",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseonsetroute.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
