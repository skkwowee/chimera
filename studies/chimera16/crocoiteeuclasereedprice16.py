"""Tactical and direct winner changes away from the same survival-conditioned anchor."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import (
    CLOCKS,
    OUT,
    SPLITS,
    TAIL,
    baseline,
    file,
    integrate,
    load,
    losses,
    matched,
    old,
    path,
    score,
    shift,
    spread,
    table,
    units,
    update,
)


def forecasts(a, b, f, direct, g, anchor, split, h, site):
    k = split + "_" + str(h) + "_"
    tmp, keep = matched(b, a, split, h)
    t = table(tmp, a, split, site)
    initial, prior = baseline(g[split] * 1.025, h)
    p = update(f, split, h, prior)
    ref = integrate(t, prior)
    survival = shift(anchor, ref, integrate(t, initial), 1)
    v = dict(mist=anchor, survival=survival)

    def tactical(tag, w):
        return shift(survival, integrate(t, p[tag]), ref, w)

    for tag in ("new", "health", "geometry", "physical", "aim", "noaim", "wrong", "nohealth", "clock", "identity"):
        v[tag] = tactical(tag, 1)
    for tag in ("new", "health", "geometry", "physical", "aim", "noaim"):
        q = direct[k + tag]
        orig = direct[k + "old"]
        v["direct_" + tag] = shift(survival, q, orig, 0.5)
        v["blend_" + tag] = shift(v["new"], q, orig, 0.5)
    for j, w in enumerate([0.25, 0.75, 1]):
        v["scale" + str(j)] = shift(survival, direct[k + "new"], direct[k + "old"], w)
    v["split"] = (v["direct_new"] + v["new"]) / 2
    v["plain"] = direct[k + "new"]
    return v, keep


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    site = spread()
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(file("direct")) as direct,
        np.load(file("net")) as f,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
    ):
        for split in SPLITS:
            for h in CLOCKS:
                v, keep = forecasts(a, b, f, direct, g, tail[split + "_finish"], split, h, site)
                groups = units(dict(r=ids), r, dict(all=keep))
                values = {name: losses(b["win"], x) for name, x in v.items()}
                for target in ("new", "direct_new", "survival"):
                    score(rows, d, groups, split, "tick" + str(h), values, ["win", "log"], target)
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
