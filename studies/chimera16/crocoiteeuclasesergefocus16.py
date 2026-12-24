"""Score risk to each side's nearest route leader on multi-player sides."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasesergefit16 import data, folds, panel, probs
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o, g, z, c, ix, deltas, _ = panel()
    h = g["h"]
    v = g["b"]
    side = v // 5
    n = len(ix)
    counts = o["live"][ix].reshape(-1, 2, 5).sum(2)

    def agg(q):
        return np.bincount(h * 2 + side, q, minlength=n * 2).reshape(n, 2)

    top = np.abs(deltas["current"][h, v, 1]) > 0.01
    unique = np.abs(deltas["current"][:, :, 1]).reshape(n, 2, 5).max(2) > 0.01
    good = unique & (counts >= 2) & o["core"][ix, None]
    y = agg(z["y"][:, 2] * top)
    rows = []
    for k, _, _ in folds(b, o["src"][ix]):
        preds = probs(k, c, z)
        preds["motion"] = z[k + "motion"][:, 2]
        for name in ["motion", "swap", "old", "now"]:
            l, rev = c["left"], c["right"]
            raw = z[k + name][:, 2]
            for tag, conversion in [("matched", name), ("orient", "now")]:
                prob = raw.copy()
                pair = raw[l] + raw[rev]
                prob[l] = pair * c[k + conversion][:, 2]
                prob[rev] = pair - prob[l]
                preds[tag + name] = prob
        np.testing.assert_allclose(preds["matchednow"], preds["split"])
        q = {name: agg(val * top) for name, val in preds.items() if name != "oracle"}
        q["flat"] = agg(preds["split"]) / counts
        for scope, s in [("T", 0), ("CT", 1)]:
            vals = {name: ((p[:, s] - y[:, s]) ** 2)[:, None] for name, p in q.items()}
            tests = [("split", tag + name) for tag in ["matched", "orient"] for name in ["motion", "old", "swap"]]
            compare(rows, d, o["r"][ix], good[:, s], 0, scope, k[:-1], vals, tests, ["first"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesergefocus.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
