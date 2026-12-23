"""Test timing-specific round values and updates from the earlier 250 ms prediction."""

import numpy as np
import pandas as pd
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclaseyarrownet16 import prev
from crocoiteeuclasezephyrsequence16 import (
    ENDS,
    OUT,
    SPLITS,
    TAIL,
    anchor,
    cumulative,
    file,
    integrate,
    intervals,
    load,
    local,
    losses,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    store,
    timeline,
    truth,
    units,
    variants,
    wake,
)


def table(b, keep, label, times, split, site, tag):
    base = np.arange(7)
    stage = (base - 1) % 3
    side = np.where(base > 3, 1.0, -1.0)
    hit = base > 0
    simple = np.c_[hit, side * hit]
    detail = np.c_[simple, hit * (stage == 0), hit * (stage == 2), side * hit * (stage == 0), side * hit * (stage == 2)]
    design = simple if tag == "simple" else detail
    obs = np.where(label > 0, 1 + 3 * (np.argmax(b["observed"], 1) // 5) + ((times[:, 0] - 33) // 32).clip(0, 2), 0)
    cases = np.broadcast_to(design, (len(label), *design.shape))
    tmp = dict(b)
    tmp[split + "_tr"] = b[split + "_tr"] & keep
    return prices(tmp, split, site, design[obs], cases)


def expectation(p, x):
    risk = intervals(x).reshape(len(p), 2, 25, 3).sum(2).reshape(len(p), 6)
    return p[:, 0] + ((p[:, 1:] - p[:, :1]) * risk).sum(1)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    _, times, _ = truth(b)
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    b["observed"] = a["y"]
    with (
        np.load(store("early")) as early,
        np.load(store("net")) as net,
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
            keep = keep & a["16_valid"]
            groups = units(dict(r=ids), r, dict(all=keep))
            _, q = anchor(prior, duel, split)
            win = shift(health, integrate(t, dict(variants(prior, q, a["live"]))["side"]), integrate(t, prior), 1)
            values = timeline(net, split, a)
            stale = list(cumulative(early, split, "cue", ENDS))
            vals = dict(wake=win, direct=shift(base, direct[split + "_32_cue"], direct[split + "_0_cue"], 0.5))
            for tag in ("simple", "time"):
                p = table(b, keep, a["y"].any(1), times, split, site, tag)
                start = expectation(p, stale)
                for key in ("race", "clock", "old"):
                    end = expectation(p, values[key])
                    vals[tag + "_" + key] = shift(health, end, start, 1)
                    vals[tag + "_" + key + "_mix"] = (win + vals[tag + "_" + key]) / 2
                    vals[tag + "_" + key + "_residual"] = shift(win, end, start, 0.5)
            score(
                rows,
                d,
                groups,
                split,
                "winner",
                {k: losses(b["win"], v) for k, v in vals.items()},
                ["win", "log"],
                "wake",
            )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
