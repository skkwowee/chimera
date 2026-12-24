"""Pair identity vs side alone with the same direct anchor."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", store)
    rows = []

    p = read("price", store)
    for k, _, warp in forecasts(b, src):
        direct = f[k + "nowdirect"]

        def outcome(val, warp=warp, direct=direct):
            q = (warp + 0.5 * (val - direct)).clip(0.001, 0.999)
            return np.c_[(val - y) ** 2, (q - y) ** 2, -y * np.log(q) - (1 - y) * np.log1p(-q)]

        values = {"side": outcome((f[k + "nowprice"] * f[k + "nowmass"]).sum(1))}
        tests = []
        for name in ["shooter", "victim", "both", "watch"]:
            for tag in ["motion", "now", "wrong", "help"]:
                values[name + tag] = outcome(p[k + name + tag])
            tests.append((name + "now", "side"))
            tests.extend([(name + "now", name + tag) for tag in ["motion", "wrong", "help"]])
        compare(rows, d, r, r >= 0, 0, "full", k[:-1], values, tests, ["integrated", "win", "logloss"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
