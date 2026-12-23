"""Refitted channel omissions at the 250 ms refresh."""

import numpy as np
import pandas as pd
from crocoiteeuclasequillfusion16 import NAMES, adjust, costs
from crocoiteeuclasequillomit16 import NAMES as OMIT
from crocoiteeuclasequillprice16 import (
    OUT,
    SPLITS,
    TAIL,
    integrate,
    load,
    losses,
    models,
    old,
    path,
    score,
    shift,
    spread,
    table,
    units,
)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    keep = a["ok"] & a["16_valid"]
    groups = units(dict(r=ids), r, dict(all=keep))
    with np.load(path("net")) as net, np.load(old("gradient")) as g, np.load(TAIL) as tail, np.load(path("omit")) as om:
        for split in SPLITS:
            k = split + "_"
            t = table(b, a, split, site)
            pred = models(net, g[split] * 1.025, k, 16)
            ref = integrate(t, pred["initial"])
            variants = dict(full=pred["cue_half"], help=pred["test_help"])
            for j in OMIT:
                variants[j] = adjust(pred["initial"], om[k + "16_" + j], om[k + "0_" + j], 0.5)
            values = {}
            for name, p in variants.items():
                v = shift(tail[k + "finish"], integrate(t, p), ref, 1)
                values[name] = np.c_[costs(a, p), losses(b["win"], v)]
            score(rows, d, groups, split, "tick16", values, NAMES + ["win", "winlog"], "full")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequillattribution.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
