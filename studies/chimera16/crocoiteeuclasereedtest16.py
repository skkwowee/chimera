"""Decompose turns and reactions to demo events."""

import numpy as np
import pandas as pd
from crocoiteeuclasequillfusion16 import NAMES, adjust, costs, old, score, units
from crocoiteeuclasequillprice16 import TAIL, integrate, losses, shift, spread, table
from crocoiteeuclasereednet16 import CLOCKS, OUT, SPLITS, file, load, path
from crocoiteeuclasereedscore16 import baseline, matched


def update(f, split, h, prior):
    k = split + "_" + str(h) + "_"
    base = f[k + "old"]
    return {tag[len(k) :]: adjust(prior, f[tag], base, 0.5) for tag in f.files if tag.startswith(k)}


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(file("fit")) as f, np.load(old("gradient")) as g, np.load(TAIL) as tail:
        for split in SPLITS:
            k = split + "_"
            for h in CLOCKS:
                tmp, keep = matched(b, a, split, h)
                t = table(tmp, a, split, site)
                initial, prior = baseline(g[split] * 1.025, h)
                pred = update(f, split, h, prior)
                pred["initial"] = initial
                ref = integrate(t, initial)
                anchor = tail[k + "finish"]
                values = {}
                for j, p in pred.items():
                    v = shift(anchor, integrate(t, p), ref, 1)
                    values[j] = np.c_[costs(a, p), losses(b["win"], v)]
                groups = units(dict(r=ids), r, dict(all=keep))
                for tag in ("now", "cue"):
                    score(rows, d, groups, split, "tick" + str(h), values, NAMES + ["win", "winlog"], tag)
                print(split, h)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedtest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
