"""Transfer to the original 679 rounds without conditioning on a preceding death."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweavedata16 import store as weave
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclasebobbin" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    z = read("grid", store)
    r = n["r"]
    ref = read("race", weave)
    y = b["win"][src]
    truth = np.eye(4)[z["code"]]
    for k, _, warp in forecasts(b, src):
        err = {}
        win = dict(warp=warp, direct=ref[k + "nowwin"], route=ref[k + "basewin"])
        for tag in ["base", "now", "old", "wrong", "fixed", "sound"]:
            p = z[k + tag]
            err[tag] = ((p - truth) ** 2).sum(1, keepdims=True)
            win[tag] = (p * z[k + "price"]).sum(1)
            win["adj" + tag] = (warp + 0.5 * (win[tag] - win["base"])).clip(0, 1)
        tests = [("now", tag) for tag in err if tag != "now"]
        compare(rows, d, r, r >= 0, 64, "grid", k[:-1], err, tests, ["sides"])
        loss = {tag: ((v - y) ** 2)[:, None] for tag, v in win.items()}
        tests += [("now", tag) for tag in ["warp", "direct", "route"]] + [
            ("adjnow", "warp"),
            ("adjnow", "adjold"),
            ("adjnow", "adjwrong"),
        ]
        compare(rows, d, r, r >= 0, 64, "grid", k[:-1], loss, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbinaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
