"""Test whether the apparent benefit of expected changes is just a larger update."""

import numpy as np
import pandas as pd
from crocoiteeuclasequillfusion16 import adjust
from crocoiteeuclasereedscore16 import NAMES, costs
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
    tilt,
    units,
    variants,
)


def grid(f, shock, k, prior, h):
    for w in (0.5, 0.75, 1.0, 1.25, 1.5):
        for tag in ("raw", "expected", "basic", "wrong"):
            yield tag + str(w), tilt(prior, shock[k + tag + "_logit"], w)
        for tag in ("dosemotion", "nonemotion", "response"):
            yield tag + str(w), adjust(prior, f[k + str(h) + "_" + tag], f[k + "0_" + tag], w)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    site = spread()
    with (
        np.load(dest("shock")) as shock,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                keep, prior, t, _, health, _, chosen = refs(
                    b, a, split, h, g[split] * 1.025, tail[split + "_finish"], hp, f, site
                )
                ref = integrate(t, prior)
                groups = units(dict(r=ids), r, dict(all=keep))
                vals = {}
                for name, v in grid(f, shock, k, prior, h):
                    side = dict(variants(prior, v, a["live"]))["side"]
                    win = shift(health, integrate(t, side), ref, 1)
                    if name == "dosemotion0.5":
                        np.testing.assert_allclose(win, chosen, atol=1e-7)
                    vals[name] = np.c_[costs(a, v), losses(b["win"], win)]
                for target in ("expected1.0", "dosemotion0.5"):
                    score(rows, d, groups, split, "tick" + str(h), vals, NAMES + ["win", "winlog"], target)
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumberscale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
