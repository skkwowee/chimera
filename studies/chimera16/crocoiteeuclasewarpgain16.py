"""Cross-landmark transfer, always keeping the target populations distinct."""

import numpy as np
import pandas as pd
from crocoiteeuclasecanthistory16 import store as cant
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasecleatcount16 import store as cleat
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import keel


def store(k):
    return OUT / ("crocoiteeuclasewarp" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    pooled = read("grow", store)
    clock = read("pool", keel)
    a = read("access", keel)
    price = read("price", wane)
    raw = read("risk", wane)
    risk = read("risk", cant)
    law = read("law", wane)
    q = read("team", cant)
    base = read("shrink", cleat)
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        delta = (
            (q[k + "one"] - law[k + "access128"] + risk[k + "onelaw"] - raw[k + "movelaw"]) * price[k + "slack128"]
        ).sum(1)
        best = (base[k + "3"] + delta).clip(0, 1)
        for scope, r, target, benchmark, part in [
            ("kill", a["r"], y[a["i"]], clock[k + "core0p30"][len(y) :], slice(len(y), None)),
            ("grid", n["r"], y, best, slice(None, len(y))),
        ]:
            pred = {key[len(k) :]: prob[part] for key, prob in pooled.items() if key.startswith(k)}
            pred["baseline"] = benchmark
            np.testing.assert_allclose(pred["originalcore"], clock[k + "core0p30"][part], atol=1e-6)
            err = {tag: ((prob - target) ** 2)[:, None] for tag, prob in pred.items()}
            tests = [(t, "baseline") for t in pred if t != "baseline"]
            tests.extend(
                [("expanded" + t, "original" + t) for t in ["core", "aim", "wrong", "rich", "pressure", "fake"]]
            )
            for tag in ["original", "expanded"]:
                tests.extend(
                    [(tag + "pressure", tag + t) for t in ("rich", "fake")]
                    + [(tag + "aim", tag + t) for t in ("core", "wrong")]
                )
            compare(rows, d, r, r >= 0, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewarpgain.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
