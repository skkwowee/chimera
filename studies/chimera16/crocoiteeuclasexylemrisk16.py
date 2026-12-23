"""Separate any-event probability from pair choice using joint quiet-category refits."""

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
    yield "conditional", first * mass
    for tag in ("help", "cue"):
        raw = race[f"{split}_32_{tag}"]
        previous = race[f"{split}_0_{tag}"]
        a = raw.sum(1, keepdims=True)
        b = previous.sum(1, keepdims=True)
        yield tag + "_raw", raw
        yield tag + "_rescale", unit(raw) * mass
        yield tag + "_timing", first * a
        yield tag + "_mix", first * (a + mass) / 2
        for c in (0.5, 0.75, 1):
            rate = expit(
                logit(p.sum(1, keepdims=True).clip(1e-8, 1 - 1e-8))
                + c * (logit(a.clip(1e-8, 1 - 1e-8)) - logit(b.clip(1e-8, 1 - 1e-8)))
            )
            yield tag + "_extra" + str(c), first * rate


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
            score(rows, d, groups, split, "race", vals, NAMES + ["pair", "win", "winlog"], "conditional")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasexylemrisk.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
