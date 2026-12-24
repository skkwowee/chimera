"""Test scalar distillation, clock and roster approximations against full adjustment."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]

    rows = []

    p = read("distill", store)
    from crocoiteeuclasehankdistill16 import weave

    h = read("data", weave)
    z = h["rich"][: len(r)]
    for k, _, warp in forecasts(b, src):
        delta = p[k + "full"]
        values = {}
        opts = {key[len(k) :]: p[key] for key in p if key.startswith(k)}
        opts.update(none=0, residual=delta - opts["scalar"])
        for tag, correction in opts.items():
            q = (warp + 0.5 * correction).clip(0.001, 0.999)
            values[tag] = np.c_[(q - y) ** 2, -y * np.log(q) - (1 - y) * np.log1p(-q), (delta - correction) ** 2]
        tests = [(tag, "none") for tag in opts if tag != "none"] + [
            ("full", tag) for tag in opts if tag not in ["full", "none"]
        ]
        for scope, mask in [
            ("all", r >= 0),
            ("slack", z[:, -8] >= 0.8),
            ("urgent", (z[:, -8] < 0.8) & (z[:, -8] >= 0)),
            ("negative", z[:, -8] < 0),
            ("close", abs(warp - 0.5) < 0.2),
        ]:
            compare(rows, d, r, mask, -1, scope, k[:-1], values, tests, ["brier", "logloss", "approx"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehankcheckvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
