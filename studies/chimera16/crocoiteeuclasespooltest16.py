"""Assess adding half the direct landmark-feature correction to Warp on scheduled reads."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweavedata16 import store as weave
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    w = read("race", weave)
    z = read("update", store)
    y = b["win"][src]
    for k, _, warp in forecasts(b, src):
        base = w[k + "nowwin"]
        err = {}
        for tag in ["base", "turn", "move", "swap", "old", "recent", "later", "stale"]:
            p = base if tag == "base" else z[k + tag]
            update = (warp + 0.5 * (p - base)).clip(0, 1)
            err[tag] = (np.c_[p, update] - y[:, None]) ** 2
        tests = [(tag, "base") for tag in err if tag != "base"] + [
            ("turn", "move"),
            ("turn", "swap"),
            ("later", "stale"),
            ("recent", "later"),
        ]
        compare(rows, d, n["r"], n["r"] >= 0, 0, "grid", k[:-1], err, tests, ["win", "adjust"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespooltest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
