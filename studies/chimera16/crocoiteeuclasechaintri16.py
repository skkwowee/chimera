"""Specific predicted victim versus marginalizing that identity."""

import numpy as np
import pandas as pd
from crocoiteeuclasechainscore16 import (
    FILE,
    GRID,
    NAMES,
    NET,
    OLD,
    OUT,
    PAIR,
    development,
    forecasts,
    integrate,
    losses,
    rank,
    sample,
    score,
    units,
)
from crocoiteeuclasechaintriangle16 import FILE as TRI


def compare(a, b, p, f, o, t, key):
    banks, joint, v = forecasts(a, b, p, f, o, key)
    np.testing.assert_array_equal(t[key + "top"], v["pair"].argmax(1))
    tri = {k[len(key) :]: integrate(t[k], v["pair"], "open") for k in t.files if k.startswith(key) and k != key + "top"}
    tri.update(soft=banks["full"], hard=banks["hard"], rank=banks["rank"])
    tri["blend"] = (tri["full"] + tri["soft"]) / 2
    return tri, {k: w * f[key + "full"][:, 0, None, None] for k, w in tri.items()}


def main():
    rows = []
    z = sample()
    d = development()[0]
    with (
        np.load(FILE) as a,
        np.load(GRID) as b,
        np.load(PAIR) as p,
        np.load(NET) as f,
        np.load(OLD) as o,
        np.load(TRI) as t,
    ):
        q = b["q"]
        meta = dict(r=z["r"][b["s"]])
        frag = a["v"].any(1)
        allplan = units(meta, q, dict(all=q >= 0))
        kills = units(meta, q, dict(killers=frag))
        for split in ("strict", "teams", "maps"):
            banks, joint = compare(a, b, p, f, o, t, split + "_")
            for j in (1, 4):
                y = a["y"][:, :, j]
                ret = units(meta, q, dict(returns=y.any(1)))
                name = NAMES[j]
                score(
                    rows,
                    d,
                    ret,
                    split,
                    name,
                    {k: rank(w[:, :, j], y) for k, w in joint.items()},
                    ["error", "source"],
                    "full",
                )
                for group, models in ((allplan, joint), (kills, banks)):
                    score(
                        rows,
                        d,
                        group,
                        split,
                        name,
                        {k: losses(w[:, :, j], y) for k, w in models.items()},
                        ["event", "brier", "nll"],
                        "full",
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechaintri.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
