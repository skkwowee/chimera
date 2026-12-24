"""Score full-grid changes and affected reads separately, accounting for displaced probability."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateentime16 import OUT, compare, data, folds, losses, read, weave
from crocoiteeuclasetartanlink16 import bank, contrasts, pairs, variants


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    bundle = bank()
    e, rev, yes, _ = pairs(a)
    i = a["i"]
    y = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    late = y & (a["dt"][i] > 32)
    ix = bundle[0]["ix"]
    j = i[e[ix]]
    count = np.bincount(j, minlength=len(i))[: len(src)]
    rows = []
    for k, _, _ in folds(b, src):
        vals = {}
        for tag, q, p in variants(a, k, bundle):
            err = p[e[ix]] + p[rev[ix]] - bundle[-1]["y"]
            metric = np.bincount(j, err**2, minlength=len(src)) + np.bincount(j, err, minlength=len(src)) ** 2
            vals[tag] = np.c_[
                losses(p, e, rev, i, late)[: len(src)], losses(p + q, e, rev, i, y)[: len(src)], metric[: len(src)]
            ]
        for scope, mask in [("all", count >= 0), ("open", count > 0), ("many", count > 1)]:
            compare(
                rows,
                d,
                n["r"],
                mask,
                0,
                scope,
                k[:-1],
                vals,
                contrasts(),
                ["time", "side", "pair", "order", "anytime", "anyside", "anypair", "anyorder", "opening"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartanscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
