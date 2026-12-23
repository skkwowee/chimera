"""Compare the chance of a gun casualty and the identity of the pair on separate grids."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemscore16 import (
    NAMES,
    OUT,
    SPLITS,
    TAIL,
    anchor,
    costs,
    file,
    integrate,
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
    unit,
    units,
    wake,
)
from scipy.special import expit, logit


def proposals(first, p, race, split):
    mass = p.sum(1, keepdims=True)
    raw = race[split + "_32_cue"]
    a = raw.sum(1, keepdims=True)
    yield "base", first * mass
    for weight in (0.25, 0.5, 0.6, 0.7, 0.8, 1):
        blend = (1 - weight) * mass + weight * a
        yield "mass" + str(round(weight * 100)), first * blend
        yield "raw" + str(round(weight * 100)), unit(raw) * blend
        yield "mean" + str(round(weight * 100)), (unit(raw) + first) * blend / 2
        yield (
            "odds" + str(round(weight * 100)),
            first * expit((1 - weight) * logit(mass.clip(1e-8, 1 - 1e-8)) + weight * logit(a.clip(1e-8, 1 - 1e-8))),
        )
    yield "no_cue", first * (mass + race[split + "_32_help"].sum(1, keepdims=True)) / 2


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"].astype(float)
    with (
        np.load(store("race")) as race,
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
            groups = units(dict(r=ids), r, dict(all=keep))
            p, q = anchor(prior, duel, split)
            first = pair[split + "_32_help"]
            vals = {}
            for name, m in proposals(first, p, race, split):
                v, _ = marginal(m)
                win = shift(health, integrate(t, v), integrate(t, prior), 1)
                joint = ((m - y) ** 2).sum(1) + (m.sum(1) - y.sum(1)) ** 2
                vals[name] = np.c_[costs(a, v), joint, losses(b["win"], win)]
            score(rows, d, groups, split, "race", vals, NAMES + ["pair", "win", "winlog"], "mass50")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseyarrowmass.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
