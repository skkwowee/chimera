"""Same correction across two clocks, compared with clock-specific incumbents."""

import numpy as np
import pandas as pd
from crocoiteeuclasechallisbase16 import data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT, spool
from crocoiteeuclasevoilefuture16 import store as voile
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    z = read("shift", store)
    ref = read("decomp", store)
    size = len(src)
    rows = []
    for k, _, warp in forecasts(b, src):
        p = {key[len(k) :]: q for key, q in z.items() if key.startswith(k)}
        p["reference"] = np.repeat(np.r_[warp, ref[k + "matchedhalf"]][:, None], 4, axis=1)
        p["combined"] = (p["reference"] + 0.5 * (p["now"] - p["direct"])).clip(0.001, 0.999)
        p["terminal"] = np.repeat(p["now"][:, 3:], 4, axis=1)
        tests = (
            [("now", tag) for tag in ["direct", "motion", "old", "swap", "reference", "terminal"]]
            + [(tag, "now") for tag in ["nowgroup", "cue"]]
            + [("nowgroup", "swapgroup"), ("cue", "fake"), ("combined", "reference")]
        )
        for scope, r, ids in [("grid", n["r"], np.arange(size)), ("death", o["r"][ix], size + np.arange(len(ix)))]:
            mask = r >= 0 if scope == "grid" else o["core"][ix]
            vals = {name: (prob[ids] - z["y"][ids, None]) ** 2 for name, prob in p.items()}
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["next", "two", "four", "terminal"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallisacross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
