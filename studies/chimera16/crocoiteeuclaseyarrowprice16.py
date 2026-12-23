"""Evaluate the incremental winner revision from fresh pair estimates at different levels of detail."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemscore16 import (
    OUT,
    SPLITS,
    TAIL,
    anchor,
    file,
    integrate,
    load,
    local,
    losses,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    unit,
    units,
    variants,
    wake,
)
from crocoiteeuclaseyarrowtime16 import estimates, prev, store


def expected(t, m):
    return t[:, -1] + ((t[:, :-1] - t[:, -1:]) * m).sum(1)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(store("net")) as net,
        np.load(store("value")) as value,
        np.load(prev("race")) as race,
        np.load(prev("pair")) as pair,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
        np.load(prev("direct")) as direct,
    ):
        for split in SPLITS:
            keep, prior, t, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            groups = units(dict(r=ids), r, dict(all=keep))
            p, q = anchor(prior, duel, split)
            ref = integrate(t, prior)
            wakewin = shift(health, integrate(t, dict(variants(prior, q, a["live"]))["side"]), ref, 1)
            raw = shift(base, direct[split + "_32_cue"], direct[split + "_0_cue"], 0.5)
            vals = dict(wake=wakewin, health=health, direct=raw)
            chance, who, clean = estimates(split, p, pair, race, net)
            earlier = race[split + "_0_cue"]
            stale = (unit(earlier) + pair[split + "_0_help"]) / 2
            before = 0.3 * prior.sum(1, keepdims=True) + 0.7 * earlier.sum(1, keepdims=True)
            for tag in ("simple", "count", "kit", "wrong", "support", "full"):
                tab = value[split + "_" + tag]
                start = expected(tab, stale * before)
                end = expected(tab, who * chance)
                same = expected(tab, stale * chance)
                vals[tag + "_absolute"] = end
                vals[tag + "_identity"] = shift(health, end, same, 1)
                vals[tag + "_timing"] = shift(health, same, start, 1)
                vals[tag + "_clean"] = shift(health, expected(tab, clean * chance), start, 1)
                vals[tag + "_update"] = shift(health, end, start, 1)
                vals[tag + "_double"] = shift(health, end, start, 2)
                vals[tag + "_blend"] = (wakewin + vals[tag + "_double"]) / 2
                vals[tag + "_residual"] = shift(wakewin, end, start, 0.5)
            for k in ("wake", "simple_update"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "winner",
                    {key: losses(b["win"], v) for key, v in vals.items()},
                    ["win", "log"],
                    k,
                )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseyarrowprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
