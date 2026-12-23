"""Compare updates with and without any loss of player health."""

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
                    dict(r=ids),
                    r,
                    dict(
                        all=keep, clean=keep & ~a[str(h) + "_damage"].any(1), damage=keep & a[str(h) + "_damage"].any(1)
                    ),
                )
                pred = dict(sable=chosen, health=health, survival=base)
                for label, net in (("joint", f), ("cond", cond)):
                    ratio = net[k + str(h) + "_dosemotion"] / net[k + "0_dosemotion"].clip(1e-12)
                    for w in (1.0,):
                        v = reweight(prior, ratio, w)
                        side = dict(variants(prior, v, a["live"]))["side"]
                        pred[label] = price(t, prior, side, health, mass, 1)

                values = {name: losses(b["win"], v) for name, v in pred.items()}
                for tag in ("joint",):
                    score(rows, d, groups, split, "tick" + str(h), values, ["win", "log"], tag)
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumberclean.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
