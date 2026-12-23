"""Compare observed changes, residual updates and teammate-rotated expectations."""

import numpy as np
import pandas as pd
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


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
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
                keep, prior, t, _, health, p, _ = refs(
                    b, a, split, h, g[split] * 1.025, tail[split + "_finish"], hp, f, site
                )
                groups = units(dict(r=ids), r, dict(all=keep, clean=keep & ~a[str(h) + "_damage"].any(1)))
                preds = dict(prior=prior, sable=p)
                for tag in ("raw", "basic", "expected", "wrong"):
                    x = shock[k + tag + "_logit"]
                    preds[tag] = tilt(prior, x)
                    if tag == "expected":
                        for name, w in (("small", 0.25), ("large", 0.75), ("full", 1)):
                            preds[name] = tilt(prior, x, w)
                        preds["mean"] = (p + preds[tag]) / 2
                vals = {}
                for name, v in preds.items():
                    side = dict(variants(prior, v, a["live"]))["side"]
                    win = shift(health, integrate(t, side), integrate(t, prior), 1)
                    vals[name] = np.c_[costs(a, v), losses(b["win"], win)]
                score(rows, d, groups, split, "tick" + str(h), vals, NAMES + ["win", "winlog"], "expected")
                mse = {
                    name: shock[k + name + "_mse"][:, [3, 4, 9, 12, 14, 16, 20, 21]]
                    for name in ("expected", "basic", "raw")
                }
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "change" + str(h),
                    mse,
                    ["hp", "armor", "near", "aim", "danger", "lines", "turn_in", "turn_out"],
                    "expected",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumbertest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
