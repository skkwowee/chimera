"""Separate immediate death, delayed pairing and the full eight-second outcome."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    from crocoiteeuclasehankoptions16 import inputs

    p, m, f, options = inputs()
    i = p["i"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    choice = np.bincount(i) > 1
    rows = []

    z = read("race", store)
    for k, _, _ in forecasts(b, src):
        vals = {}
        total = np.add.reduceat(p[k + "now"] ** 2, first)
        actual = np.add.reduceat(p[k + "now"] * p["y"], first)
        for name in [
            "now",
            "contact",
            "turn",
            "realdamage",
            "wrongdamage",
            "realfire",
            "wrongfire",
            "realcue",
            "wrongcue",
            "realall",
            "wrongall",
        ]:
            source = m if name == "now" else z
            a = source[k + name + "fast"]
            b1 = source[k + name + "chain"]
            delayed = (b1 - m["y"]) ** 2
            c1 = 1 - f[k + "nowmass"][:, 0] if name == "now" else z[k + name + "any"]
            pair = total * b1 * b1 - 2 * actual * b1 + m["y"] + delayed
            vals[name] = np.c_[(a - m["early"]) ** 2, delayed, pair, (c1 - (f["state"] > 0)) ** 2]
        tests = [(tag, "now") for tag in vals if tag != "now"] + [
            ("real" + tag, "wrong" + tag) for tag in ["fire", "damage", "cue", "all"]
        ]
        for scope, mask in [("all", r >= 0), ("choice", choice), ("open", np.maximum.reduceat(~p["blocked"], first))]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["fast", "delayed", "pair", "any"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehankfast.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
