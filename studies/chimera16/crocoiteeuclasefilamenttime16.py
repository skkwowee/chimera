"""Joint Brier for a named pairing one to eight seconds away or the residual outcome."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", store)
    rows = []

    p = read("pair", store)
    c = read("lead", store)
    q = read("react", store)
    a, bk = c["forward"], c["reverse"]
    i = p["i"][a]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    event = (p["y"][a] | p["y"][bk]) & (f["dt"][i] >= 64)
    residual = 1 - np.add.reduceat(event.astype(float), first)
    for k, _, _ in forecasts(b, src):
        m = f[k + "nowmass"]
        total = p[k + "now"][a] * m[i, 1] + p[k + "now"][bk] * m[i, 2]
        vals = {}
        for tag in [
            "motion",
            "now",
            "wrong",
            "old",
            "help",
            "sound",
            "prior",
            "turn",
            "move",
            "full",
            "soundopp",
            "soundself",
            "otheropp",
        ]:
            key = k + tag + "64"
            prob = total * (c[key] if key in c else q[key])
            other = 1 - np.add.reduceat(prob, first)
            vals[tag] = np.c_[
                np.add.reduceat((prob - event) ** 2, first) + (other - residual) ** 2, (other - residual) ** 2
            ]
        tests = (
            [("now", name) for name in ["motion", "old", "wrong"]]
            + [(name, "now") for name in ["help", "sound", "prior", "turn", "move", "full"]]
            + [("turn", "move"), ("soundopp", "full"), ("soundopp", "soundself"), ("soundopp", "otheropp")]
        )
        for scope, mask in [("all", r >= 0), ("choice", np.bincount(i) > 1)]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["pair", "timing"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamenttime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
