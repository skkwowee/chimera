"""Separate probability changes, branch pricing and the matching direct subtraction."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", store)
    rows = []

    actual = np.eye(3)[f["state"]]
    for k, _, warp in forecasts(b, src):
        err = {}
        base = f[k + "nowdirect"]
        price = f[k + "nowprice"]
        for tag in ["base", "now", "old", "fixed", "wrong", "moved", "sound", "other"]:
            p = f[k + tag + "mass"]
            direct = f[k + tag + "direct"]
            branch = f[k + tag + "price"]
            val = (p * branch).sum(1)
            fixed = (p * price).sum(1)
            own = (warp + 0.5 * (val - direct)).clip(0.001, 0.999)
            common = (warp + 0.5 * (fixed - base)).clip(0.001, 0.999)
            err[tag] = np.c_[
                ((p - actual) ** 2).sum(1),
                (p[:, 0] - actual[:, 0]) ** 2,
                (np.c_[direct, val, own, common] - y[:, None]) ** 2,
            ]
        tests = [("now", key) for key in ["base", "old", "fixed", "wrong", "moved"]] + [
            ("sound", "now"),
            ("sound", "other"),
        ]
        compare(
            rows,
            d,
            r,
            r >= 0,
            0,
            "full",
            k[:-1],
            err,
            tests,
            ["state", "timing", "direct", "integrated", "own", "common"],
        )
        base = warp.clip(0.001, 0.999)
        pred = (warp + 0.5 * ((f[k + "nowmass"] * price).sum(1) - f[k + "nowdirect"])).clip(0.001, 0.999)
        values = {
            tag: np.c_[(z - y) ** 2, -y * np.log(z) - (1 - y) * np.log1p(-z), z - y]
            for tag, z in [("baseline", base), ("update", pred)]
        }
        for scope, mask in [
            ("full", r >= 0),
            ("early", n["age"] < 640),
            ("mid", (n["age"] >= 640) & (n["age"] < 1280)),
            ("late", n["age"] >= 1280),
            ("close", abs(warp - 0.5) < 0.2),
            ("far", abs(warp - 0.5) >= 0.2),
        ]:
            compare(rows, d, r, mask, 0, scope, k[:-1], values, [("update", "baseline")], ["win", "logloss", "bias"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
