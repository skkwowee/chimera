"""Test five-way forecasts and their direct and integrated round values on the core grid."""

import numpy as np
import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, store
from crocoiteeuclasebraidfit16 import data
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweavedata16 import store as weave
from crocoiteeuclaseweftinfluence16 import forecasts


def main():

    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    p = read("grid", store)
    ref = read("race", weave)
    rows = []
    for k, _, warp in forecasts(b, src):
        base = p[k + "nowdirect"]
        np.testing.assert_allclose(base, ref[k + "nowwin"], atol=1e-6)
        values = {}
        actual = np.eye(5)[p["state"]]
        for tag in ["now", "cover", "fake", "prior", "cross", "edge", "sound", "other"]:
            mass = p[k + tag]
            direct = p[k + tag + "direct"]
            integrated = (mass * p[k + "price"]).sum(1)
            updated = (warp + 0.5 * (direct - base)).clip(0, 1)
            chain = (warp + 0.5 * (integrated - base)).clip(0, 1)
            values[tag] = np.c_[
                ((mass - actual) ** 2).sum(1),
                ((mass[:, 3:] - actual[:, 3:]) ** 2).sum(1),
                (np.c_[direct, integrated, updated, chain] - y[:, None]) ** 2,
            ]
        tests = [(tag, "now") for tag in values if tag != "now"] + [
            ("cover", "fake"),
            ("cover", "prior"),
            ("sound", "other"),
        ]
        compare(
            rows,
            d,
            r,
            r >= 0,
            0,
            "grid",
            k[:-1],
            values,
            tests,
            ["state", "live", "win", "integrated", "adjust", "blend"],
        )
        vals = {tag: np.c_[v[:, 3], v[:, 5]] for tag, v in values.items()}
        vals["direct"] = values["now"][:, [2, 4]]
        compare(rows, d, r, r >= 0, 0, "transfer", k[:-1], vals, [(tag, "direct") for tag in values], ["win", "adjust"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidtest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
