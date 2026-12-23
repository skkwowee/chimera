"""Keep pair identity fixed when measuring how cue ablations affect fight timing."""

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


def forecasts(split, p, first, race, net, hazard):
    mass = p.sum(1, keepdims=True)
    full = race[split + "_32_cue"]
    chance = full.sum(1, keepdims=True)
    who = (first + unit(full)) / 2
    mix = 0.3 * mass + 0.7 * chance
    prefix = split + "_"
    for key in net.files:
        if key.startswith(prefix):
            name = key[len(prefix) :]
            raw = net[key]
            yield name, who * (0.3 * mass + 0.7 * raw.sum(1, keepdims=True))
            if name != "cue":
                yield "slot_" + name, (first + unit(raw)) * 0.5 * mix
    yield "plain", who * (0.3 * mass + 0.7 * race[split + "_32_help"].sum(1, keepdims=True))
    yield "old", first * mass
    yield "half", first * (mass + chance) * 0.5
    for name in ("base", "context", "cue", "shuffle"):
        direct = hazard[prefix + name + "128"][:, None]
        yield "direct_" + name, who * direct
        yield "blend_" + name, who * (direct + mix) * 0.5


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
        np.load(store("hazard")) as hazard,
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
                for name, m in forecasts(split, p, first, race, net, hazard)
            }
            score(rows, d, groups, split, "cue", vals, NAMES + ["pair", "win", "winlog"], "cue")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseyarrowscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
