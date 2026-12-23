"""Compare direct winner and tactical forecasts holding the same survival and health anchor."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemsequence16 import (
    OUT,
    SPLITS,
    TAIL,
    anchor,
    file,
    integrate,
    law,
    load,
    local,
    losses,
    marginal,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    store,
    table,
    truth,
    units,
    variants,
    wake,
)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    label, _, valid = truth(b)
    with np.load(store("data")) as f:
        row, col = np.where(f["mask"])
    with (
        np.load(store("direct")) as direct,
        np.load(store("branch")) as branch,
        np.load(store("pair")) as pair,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            keep, prior, t, base, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            keep = keep & valid
            groups = units(dict(r=ids), r, dict(all=keep))
            p, q = anchor(prior, duel, split)
            wakewin = shift(health, integrate(t, dict(variants(prior, q, a["live"]))["side"]), integrate(t, prior), 1)
            vals = dict(wake=wakewin, base=base, health=health)
            price = table(b, split, label, keep)
            for tag in ("help", "cue", "aim"):
                new = direct[split + "_32_" + tag]
                stale = direct[split + "_0_" + tag]
                vals[tag + "_direct"] = shift(base, new, stale, 0.5)
                vals[tag + "_raw"] = new
                vals[tag + "_mix"] = shift(wakewin, new, stale, 0.25)
                for h in (0, 32):
                    v = pair[f"{split}_{h}_{tag}"]
                    x, _ = marginal(v)
                    side = dict(variants(prior, x, a["live"]))["side"]
                    # Values from pairing conditional probabilities with a common event mass.
                    u = law(
                        row,
                        col,
                        len(r),
                        v * p.sum(1, keepdims=True),
                        branch[split + ("_stale_branch" if h == 0 else "_help_branch")],
                    )
                    future = (price * u).sum(1)
                    odds = integrate(t, side)
                    if h == 0:
                        initial = future
                        start = odds
                for factor in (0.5, 1, 1.5):
                    key = tag + str(factor)
                    vals[key + "_law"] = shift(health, future, initial, factor)
                    vals[key + "_first"] = shift(health, odds, start, factor)
                    vals[key + "_blend"] = (vals[key + "_law"] + wakewin) / 2
                    vals[key + "_delta"] = shift(wakewin, future, initial, factor)
            score(
                rows,
                d,
                groups,
                split,
                "price",
                {k: losses(b["win"], v) for k, v in vals.items()},
                ["win", "log"],
                "wake",
            )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasexylemprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
