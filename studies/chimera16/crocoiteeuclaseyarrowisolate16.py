"""Check incremental turn terms after historical step proximity."""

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
    unit,
    units,
    wake,
)
from crocoiteeuclaseyarrownet16 import prev, store


def forecasts(split, p, first, race, net, turn, pivot):
    mass = p.sum(1, keepdims=True)
    full = race[split + "_32_cue"]
    who = (first + unit(net[split + "_nostep"])) / 2
    mix = 0.3 * mass + 0.7 * full.sum(1, keepdims=True)
    yield "current", who * mix
    prefix = split + "_"
    for key in [*turn.files, *pivot.files]:
        if key.startswith(prefix):
            name = key[len(prefix) :]
            raw = turn[key] if key in turn.files else pivot[key]
            a = 0.3 * mass + 0.7 * raw.sum(1, keepdims=True)
            yield name, who * a


def evaluate(b, a, t, prior, health, y, m):
    v, _ = marginal(m)
    win = shift(health, integrate(t, v), integrate(t, prior), 1)
    joint = ((m - y) ** 2).sum(1) + (m.sum(1) - y.sum(1)) ** 2
    return np.c_[costs(a, v), joint, losses(b["win"], win)]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prev("data")) as f:
        y = f["y"].astype(float)
    with (
        np.load(store("net")) as net,
        np.load(store("turn")) as turn,
        np.load(store("pivot")) as pivot,
        np.load(prev("race")) as race,
        np.load(prev("pair")) as pair,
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
            p, _ = anchor(prior, duel, split)
            first = pair[split + "_32_help"]
            vals = {
                name: evaluate(b, a, t, prior, health, y, m)
                for name, m in forecasts(split, p, first, race, net, turn, pivot)
            }
            for ref in ("range", "earlystep"):
                score(rows, d, groups, split, "turn", vals, NAMES + ["pair", "win", "winlog"], ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseyarrowisolate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
