"""Landmark-level forecast errors, integrating future kills only over fitted probabilities."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    z = read("anchor", store)
    p = read("pair", store)
    q = read("value", store)
    tags = ["gap", "path", "aim", "wrong", "stale", "arc", "cue"]
    names = ["trade", "repeat", "damage", "win", "mix"]
    many = np.bincount(p["u"]) > 1
    for k, _, _ in folds(b, src):
        err = {
            t: np.column_stack([(q[k + t + task] - q[task if task != "mix" else "win"]) ** 2 for task in names])
            for t in tags
        }
        tests = [("aim", t) for t in tags if t != "aim"]
        for scope, mask in dict(all=z["i"] >= 0, multi=many, single=~many).items():
            compare(rows, d, r[z["i"]], mask, 0, scope, k[:-1], err, tests, names)
            mix = {t: err[t][:, 4:] for t in tags}
            mix["direct"] = err["aim"][:, 3:4]
            compare(rows, d, r[z["i"]], mask, 0, scope, k[:-1], mix, [(t, "direct") for t in tags], ["victory"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomteam.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
