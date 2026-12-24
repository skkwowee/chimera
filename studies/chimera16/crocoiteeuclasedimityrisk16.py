"""Paired tests for the return branch, the marked race and integrated round probabilities."""

import numpy as np
import pandas as pd
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimitysupport16 import folds, pop, read, store, weave
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    h = f["h"]
    r = n["r"]
    z = read("escape", store)
    vict = read("victim", store)
    anchor = read("value", store)
    actual = f["y"][:, 3]
    traded = a["reply"] <= 128
    at_risk = np.bincount(h, actual & (f["space"][:, 1] > 1))[: len(src)] > 0
    rows = []
    tests = [("own", "count"), ("now", "own"), ("path", "now"), ("path", "count"), ("path", "swap"), ("cue", "path")]
    for k, _, _ in folds(b, src):
        values = {}
        wins = {}
        q = vict[k + "joint"]

        def add(x):
            return np.bincount(h, x)[: len(src)]

        for tag in ["count", "own", "now", "path", "swap", "cue"]:
            p = z[k + tag]
            er = q * p - actual * traded[h]
            rest = q - actual - er
            values[tag] = np.c_[
                add(actual * (p - traded[h]) ** 2), add(er) ** 2, add(er**2 + rest**2) + add(q - actual) ** 2
            ]
            wins[tag] = ((z[k + tag + "win"] - z["y"]) ** 2)[:, None]
        for tag in ["warp", "joint"]:
            wins[tag] = ((anchor[k + tag] - z["y"]) ** 2)[:, None]
        compare(
            rows, d, r, at_risk, 0, "given", k[:-1], {name: w[:, :1] for name, w in values.items()}, tests, ["trade"]
        )
        compare(
            rows,
            d,
            r,
            r >= 0,
            0,
            "all",
            k[:-1],
            {name: w[:, 1:] for name, w in values.items()},
            tests,
            ["traded", "marked"],
        )
        compare(
            rows,
            d,
            r,
            r >= 0,
            0,
            "all",
            k[:-1],
            wins,
            tests + [("count", "joint"), ("path", "joint"), ("path", "warp")],
            ["win"],
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedimityrisk.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
