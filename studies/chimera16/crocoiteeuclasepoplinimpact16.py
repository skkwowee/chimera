"""Projected pressure corrections on the scheduled development grid."""

import pandas as pd
from crocoiteeuclasechallisbase16 import store as challis
from crocoiteeuclasepoplinfit16 import data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    z = read("flow", store)
    ref = read("shift", challis)
    rows = []
    for k, _, warp in forecasts(b, src):
        for j in [0, 1]:
            vals = {tag: z[k + tag + str(j)] for tag in ["drift", "old", "wrong", "reverse", "lag"]}
            vals["now"] = ref[k + "now"][: len(src), j]
            vals["warp"] = warp
            vals["adjusted"] = (warp + 0.5 * (vals["drift"] - ref[k + "direct"][: len(src), 0])).clip(0.001, 0.999)
            tests = [("drift", tag) for tag in vals if tag not in ["drift", "adjusted"]] + [("adjusted", "warp")]
            err = {key: ((p - ref["y"][: len(src)]) ** 2)[:, None] for key, p in vals.items()}
            compare(rows, d, n["r"], n["r"] >= 0, j, "all", k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepoplinimpact.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
