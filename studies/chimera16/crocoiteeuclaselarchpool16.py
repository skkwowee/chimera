"""Integrate signed counts of exposed-player outcomes over all directed pairs."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclasejadescale16 import shift
from crocoiteeuclaselarchnet16 import DATA, OUT, SPLITS, load
from crocoiteeuclaselarchnet16 import FILE as NET
from crocoiteeuclaselarchprice16 import GALE, prices, spread
from crocoiteeuclaselarchrace16 import FILE as RACE
from crocoitefeedscore16 import units


def main():
    b, z, d, _ = load()
    n = len(b["s"])
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(DATA) as a, np.load(NET) as net, np.load(RACE) as multi, np.load(GALE) as gale:
        q = a["q"]
        sign = np.where(a["p"] < 5, 1.0, -1.0)
        count = np.bincount(q, minlength=n)
        groups = units(dict(r=ids), r, dict(all=r >= 0, multiple=count >= 2))

        def pool(x):
            out = np.zeros((n, x.shape[1]))
            np.add.at(out, q, x * sign[:, None])
            return out

        state = np.c_[spread(), pool(np.ones((len(q), 1)))]
        empty = np.empty((n, 1, 0))
        for split in SPLITS:
            k = split + "_"
            direct = gale[k + "spread_direct"]
            anchor = gale[k + "spread_scaled"]
            vals = dict(direct=direct, anchor=anchor)
            vals["counts"] = prices(b, split, state, empty[:, 0], empty)[:, 0]
            vals["static"] = prices(
                b,
                split,
                np.c_[state, pool(np.c_[a["base"][:, 12:14], a["full"][:, 1], a["base"][:, 2]])],
                empty[:, 0],
                empty,
            )[:, 0]
            variants = ["base", "full", "wrong", "move", "cue"]
            for key, y in dict(
                race=a["first"],
                cover=a["cover"][:, None],
                hurt=(a["incoming"] <= 128)[:, None],
                death=(a["down"] <= 128)[:, None],
            ).items():
                cases = np.stack(
                    [pool(multi[k + v] if key == "race" else net[k + key + "_" + v][:, None]) for v in variants], axis=1
                )
                pred = prices(b, split, state, pool(y), cases)
                for i, v in enumerate(variants):
                    vals[key + "_" + v] = pred[:, i]
                vals[key + "_shift"] = shift(anchor, vals[key + "_full"], vals[key + "_base"], 1)
            costs = {key: losses(b["win"], p) for key, p in vals.items()}
            for ref in ("direct", "anchor", "counts"):
                score(rows, d, groups, split, "pool", costs, ["win", "log"], ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselarchpool.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
