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
    h = read("react", store)
    mix = read("mix", store)
    price = read("price", keel)
    clock = read("clock", keel)
    prev = read("contact", warp)
    row, v = q["row"], q["v"]
    live = a["live"]
    truth = np.c_[q["target"], ~q["target"].any(1)]
    for k, _, _ in folds(b, src):
        vals = {key[len(k) :]: prob for key, prob in h.items() if key.startswith(k)}
        np.testing.assert_array_equal(vals["sound25"], mix[k + "sound25"])
        vals["view25"] = mix[k + "view25"]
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
                ((pred * price[k + "routefull"]).sum(1) - clock["y"]) ** 2,
                ((pred - truth) ** 2).sum(1),
                (pred[:, -1] - truth[:, -1]) ** 2,
                (pred[:, 5:10].sum(1) - truth[:, 5:10].sum(1)) ** 2,
            ]
        tests = [("sound25", t) for t in vals if t != "sound25"] + [
            ("motion25", "rotated25"),
            ("response25", "fakecue25"),
            ("recent25", "swapped25"),
            ("joint25", "local"),
            ("joint25", "view25"),
        ]
        for scope, mask in dict(
            all=a["i"] >= 0,
            early=a["age"] < 16 * 64,
            multi=live.reshape(-1, 2, 5).sum(2).min(1) > 1,
            late=a["age"] >= 26 * 64,
        ).items():
            compare(
                rows, d, a["r"], mask & ~q["multiple"], 0, scope, k[:-1], err, tests, ["victory", "joint", "none", "ct"]
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewefteffect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
