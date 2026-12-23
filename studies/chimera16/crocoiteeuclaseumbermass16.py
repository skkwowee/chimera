"""Does the price of tactical advantage need the prior death probability?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseumberprice16 import (
    OUT,
    SPLITS,
    TAIL,
    dest,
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
    units,
    variants,
)
from crocoiteeuclaseumberwho16 import reweight


def price(t, prior, side, health, mass, scale):
    original = prior.sum(1, keepdims=True)
    factor = mass / original.clip(1e-10)
    return shift(health, integrate(t, side * factor), integrate(t, prior * factor), scale)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    site = spread()
    with (
        np.load(dest("cond")) as cond,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                keep, prior, t, base, health, _, chosen = refs(
                    b, a, split, h, g[split] * 1.025, tail[split + "_finish"], hp, f, site
                )
                mass = prior.sum(1, keepdims=True)
                groups = units(
                    dict(r=ids), r, dict(all=keep, quiet=keep & (mass[:, 0] < 0.25), active=keep & (mass[:, 0] >= 0.25))
                )
                pred = dict(sable=chosen, health=health, survival=base)
                for label, net in (("joint", f), ("cond", cond)):
                    ratio = net[k + str(h) + "_dosemotion"] / net[k + "0_dosemotion"].clip(1e-12)
                    for w in (0.5, 1.0, 1.5):
                        v = reweight(prior, ratio, w)
                        side = dict(variants(prior, v, a["live"]))["side"]
                        for name, u, scale in (
                            ("old", mass, 1),
                            ("two", mass, 2),
                            ("root", np.sqrt(mass), 1),
                            ("floor", mass.clip(0.25), 1),
                            ("half", 0.5, 1),
                            ("flat", 1, 1),
                            ("flatlow", 1, 0.25),
                        ):
                            pred[label + str(w) + name] = price(t, prior, side, health, u, scale)
                np.testing.assert_allclose(pred["joint0.5old"][keep], chosen[keep], atol=1e-7)
                values = {name: losses(b["win"], v) for name, v in pred.items()}
                for tag in ("sable",):
                    score(rows, d, groups, split, "tick" + str(h), values, ["win", "log"], tag)
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumbermass.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
