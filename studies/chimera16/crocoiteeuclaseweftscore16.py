"""Evaluate mixture training and controls at the same untied kills."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import keel
from crocoiteeuclasewarpsample16 import store as warp


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    a = read("access", keel)
    q = read("risk", keel)
    h = read("mix", store)
    prev = read("contact", warp)
    row, v = q["row"], q["v"]
    live = a["live"]
    truth = np.c_[q["target"], ~q["target"].any(1)]
    for k, _, _ in folds(b, src):
        vals = {key[len(k) :]: prob for key, prob in h.items() if key.startswith(k)}
        vals["local"] = q[k + "viewrisk"]
        vals["transfer"] = prev[k + "extracue"]
        vals["blend"] = (vals["local"] + vals["transfer"]) / 2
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
        tests = (
            [("view50", tag) for tag in err if tag != "view50"]
            + [(t, "local") for t in err if t not in ("local", "view50")]
            + [("sound50", "fake50"), ("sound50", "sound100"), ("sound50", "sound0")]
        )
        for scope, mask in dict(
            all=a["i"] >= 0,
            early=a["age"] < 16 * 64,
            multi=live.reshape(-1, 2, 5).sum(2).min(1) > 1,
            late=a["age"] >= 26 * 64,
        ).items():
            compare(rows, d, a["r"], mask & ~q["multiple"], 0, scope, k[:-1], err, tests, ["joint", "none", "ct"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweftscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
