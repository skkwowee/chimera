"""Compare transferable identity forecasts against the immediately post-kill fits."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import keel


def store(k):
    return OUT / ("crocoiteeuclasewarp" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    a = read("access", keel)
    q = read("risk", keel)
    score = read("contact", store)
    row, v = q["row"], q["v"]
    live = a["live"]
    truth = np.c_[q["target"], ~q["target"].any(1)]
    for k, _, _ in folds(b, src):
        vals = {key[len(k) :]: prob for key, prob in score.items() if key.startswith(k)}
        vals["local"] = q[k + "viewrisk"]
        vals["blend"] = (vals["local"] + vals["extraview"]) / 2
        err = {}
        for tag, prob in vals.items():
            law = np.zeros_like(live, float)
            law[row, v] = prob
            mass = law.sum(1)
            pred = np.c_[law / mass.clip(1)[:, None], 1 - mass.clip(0, 1)]
            err[tag] = np.c_[
                ((pred - truth) ** 2).sum(1),
                (pred[:, -1] - truth[:, -1]) ** 2,
                (pred[:, 5:10].sum(1) - truth[:, 5:10].sum(1)) ** 2,
            ]
        tests = [("extraview", tag) for tag in err if tag != "extraview"] + [
            ("blend", "local"),
            ("extracue", "extrafake"),
        ]
        for scope, mask in dict(
            all=a["i"] >= 0, early=a["age"] < 16 * 64, multi=live.reshape(-1, 2, 5).sum(2).min(1) > 1
        ).items():
            compare(rows, d, a["r"], mask & ~q["multiple"], 0, scope, k[:-1], err, tests, ["joint", "none", "ct"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewarpsurvive.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
