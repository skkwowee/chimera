"""Recalibrate the conditional victim separately from the chance of a death."""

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
    units,
    variants,
)


def reweight(prior, ratio, w):
    raw = prior * ratio**w
    return raw * (prior.sum(1, keepdims=True) / raw.sum(1, keepdims=True).clip(1e-12))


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
                keep, prior, t, _, health, p, _ = refs(
                    b, a, split, h, g[split] * 1.025, tail[split + "_finish"], hp, f, site
                )
                ref = integrate(t, prior)
                groups = units(dict(r=ids), r, dict(all=keep))
                vals = {}
                pred = dict(prior=prior, reference=p)
                for tag in ("dosemotion", "response", "nonemotion"):
                    start = k + "0_" + tag
                    end = k + str(h) + "_" + tag
                    for w in (0.5, 0.75, 1.0, 1.25, 1.5) if tag == "dosemotion" else (1.0,):
                        for name, net in [("direct", cond), ("joint", f)]:
                            ratio = net[end] / net[start].clip(1e-12)
                            pred[name + tag + str(w)] = reweight(prior, ratio, w)
                        pred[tag + str(w)] = adjust(prior, f[end], f[start], w)
                for name, v in pred.items():
                    side = dict(variants(prior, v, a["live"]))["side"]
                    win = shift(health, integrate(t, side), ref, 1)
                    vals[name] = np.c_[costs(a, v), losses(b["win"], win)]
                for target in ("directdosemotion1.0", "reference"):
                    score(rows, d, groups, split, "tick" + str(h), vals, NAMES + ["win", "winlog"], target)
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumberwho.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
