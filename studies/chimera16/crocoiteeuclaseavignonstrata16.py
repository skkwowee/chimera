"""Audit fixed forecasts by series and as-of sightline and cue strata."""

import numpy as np
import pandas as pd
from crocoiteeuclaseavignonbook16 import OUT, cache, data, folds, path, predictors, read, weave
from crocoiteeuclasesateentime16 import compare


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    z = read("bridge", path)
    s = read("seed", cache)
    react = read("react", cache)
    i = a["i"]
    r = n["r"]

    def any_edge(mask):
        return np.bincount(i, mask)[: len(r)] > 0

    wall = any_edge(a["wall0"][i, a["u"], a["v"]])
    gun = any_edge(react["hidden"] & react["gun"])
    step = any_edge(react["hidden"] & react["step"])
    event = a["dt"][: len(r)] <= 128
    uid, h, num = np.unique(r, return_inverse=True, return_counts=True)
    series, g, size = np.unique(d.series.to_numpy()[uid], return_inverse=True, return_counts=True)
    rows = []
    for k, _, _ in folds(b, src):
        vals = {name: ((p - event) ** 2)[:, None] for name, p in predictors(k, z, s)}
        for tag, mask in [
            ("wall", wall),
            ("blocked", ~wall),
            ("gun", gun),
            ("step", step),
            ("hiddenstep", step & ~wall),
            ("hiddengun", gun & ~wall),
            ("quiet", ~gun & ~step),
        ]:
            compare(
                rows, d, r, mask, 0, tag, k[:-1], vals, [("cue", "arles"), ("cue", "swap"), ("cue", "none")], ["event"]
            )
        for name in ["arles", "swap", "none"]:
            err = (vals["cue"] - vals[name]).ravel()
            totals = np.bincount(g, np.bincount(h, err) / num)
            leave = (totals.sum() - totals) / (len(uid) - size)
            idx = np.argsort(totals)[5:]
            print(k, name, len(series), sum(totals < 0), leave.min(), leave.max(), totals[idx].sum() / size[idx].sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseavignonstrata.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
