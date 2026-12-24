"""Compare turn heads against matched cue controls and linear probabilities."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixscore16 import OUT, compare, data, folds, groups, read, store, weave


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read("net", store)
    masks = groups(a, l, src)
    r = a["r"][a["i"]][l["eligible"]]
    rows = []
    for j, (tag, end) in enumerate([("fit", 28), ("long", 60)]):
        old = read(tag, store)
        y = l["delay"][l["eligible"]] <= end
        for k, _, _ in folds(b, src):
            p = {name[len(k) :]: v[:, j] for name, v in z.items() if name.startswith(k)}
            p["linear"] = old[k + "both"]
            vals = {}
            for name, x in p.items():
                x = x.astype(float).clip(1e-8, 1 - 1e-8)
                vals[name] = np.c_[(x - y) ** 2, -np.where(y, np.log(x), np.log1p(-x))]
            for scope, take in masks.items():
                mask = take[l["eligible"]]
                compare(
                    rows,
                    d,
                    r,
                    mask,
                    0,
                    tag + scope,
                    k[:-1],
                    vals,
                    [("full", t) for t in p if t != "full"],
                    ["brier", "log"],
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixjudge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
