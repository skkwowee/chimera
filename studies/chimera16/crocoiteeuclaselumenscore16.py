"""Quantify the incremental information from shot-clock geometry on wounded contacts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import OUT, score, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclaselumennet16 import SPLITS, data, outcomes, store


def main():
    b, d, v = data()
    ids, r = np.unique(v["r"], return_inverse=True)
    with np.load(store("cap")) as f:
        cap = dict(f)
    keep = cap["keep"]
    groups = units(dict(r=ids), r, dict(all=keep))
    y = outcomes(v)
    names = ["capVictim", "capShooter", "ally", "victim", "shooter", "self", "repeat", "trade", "win", "fast"]
    rows = []
    with np.load(store("net")) as net, np.load(knell("risk")) as prev:
        for split in SPLITS:
            k = split + "_"
            vals = {name[len(k) :]: (net[name] - y) ** 2 for name in net if name.startswith(k)}
            for ref in ("age", "range", "aim"):
                score(rows, d, groups, split, "fresh", vals, names, ref)
            old = {name: v[:, :5] for name, v in vals.items()}
            old["old"] = (np.c_[cap[k + "visible"], prev[k + "visible100"]] - y[:, :5]) ** 2
            score(rows, d, groups, split, "clock", old, names[:5], "old")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselumenscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
