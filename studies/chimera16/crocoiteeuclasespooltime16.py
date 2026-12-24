"""As-of comparisons and survivor diagnostics with the same event, player and deadline."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasespooldata16 import LAGS
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    p = read("trade", store)
    f = read("field", store)
    i, j = f["i"], f["j"]
    r = o["r"][i]
    lag = o["lag"][i]
    ev = o["event"][i]
    core = o["core"][i]
    y = f["reply"]
    tags = ["state", "now", "pre", "old", "swap", "fixed", "side", "cues", "wrong", "damage", "risk", "change"]
    tests = [("now", tag) for tag in tags if tag != "now"] + [("cues", "wrong")]
    for k, _, _ in folds(b, o["src"]):
        errors = {
            tag: (np.c_[p[k + tag + "reply"], p[k + tag + "hit"]] - np.c_[y, f["delay"] <= 32]) ** 2 for tag in tags
        }
        for a in LAGS:
            mask = core & (lag == a)
            compare(rows, d, r, mask, a, "live", k[:-1], errors, tests, ["reply", "damage"])
            compare(
                rows,
                d,
                r,
                mask & f["multiple"],
                a,
                "peers",
                k[:-1],
                errors,
                [("now", "swap"), ("now", "old"), ("cues", "wrong")],
                ["reply", "damage"],
            )
        for last in [32, 64]:
            common = np.unique(ev[core & (lag == last)])
            prior = {}
            for a in LAGS:
                if a > last:
                    continue
                pick = (lag == a) & np.isin(ev, common)
                keys = ev[pick] * 10 + j[pick]
                if a == 0:
                    ref = keys
                    target = y[pick]
                np.testing.assert_array_equal(ref, keys)
                np.testing.assert_array_equal(target, y[pick])
                prior[str(a)] = np.column_stack(
                    [
                        (p[k + tag][pick] - target) ** 2
                        for tag in ["nowreply", "nowlocal", "oldreply", "statereply", "damagereply"]
                    ]
                )
                if a:
                    pairs = [(str(a), "0")]
                    if a > 8:
                        pairs.append((str(a), str(LAGS[LAGS.index(a) - 1])))
                    compare(
                        rows,
                        d,
                        r[pick],
                        pick[pick],
                        a,
                        "through" + str(last),
                        k[:-1],
                        prior,
                        pairs,
                        ["pooled", "local", "frozen", "state", "damagehistory"],
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespooltime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
