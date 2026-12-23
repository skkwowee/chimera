"""Separate event mass from source identity and price top candidate exclusions."""

import numpy as np
import pandas as pd
from crocoiteeuclasechainscore16 import normalize
from crocoiteeuclasechaintri16 import (
    FILE,
    GRID,
    NAMES,
    NET,
    OLD,
    OUT,
    PAIR,
    TRI,
    compare,
    development,
    losses,
    rank,
    sample,
    score,
    units,
)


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
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            _, joint = compare(a, b, p, f, o, t, key)
            for j in (1, 4):
                y = a["y"][:, :, j]
                ret = units(meta, q, dict(returns=y.any(1)))
                name = NAMES[j]
                soft = joint["soft"][:, :, j]
                mass = soft.sum(1, keepdims=True)
                tri = normalize(joint["full"][:, :, j])
                shape = normalize(soft)
                scores = dict(
                    soft=soft,
                    hard=mass * tri,
                    mix=mass * (tri + shape) / 2,
                    confident=mass * (0.8 * tri + 0.2 * shape),
                    product=mass * normalize((tri + 0.01) * shape),
                    tri=joint["full"][:, :, j],
                )
                scores["guide"] = mass * (0.5 * normalize(joint["rank"][:, :, j]) + 0.5 * shape)
                allplan = units(meta, q, dict(all=q >= 0, warm=mass[:, 0] >= 0.05))
                score(
                    rows, d, ret, split, name, {k: rank(w, y) for k, w in scores.items()}, ["error", "source"], "soft"
                )
                score(
                    rows,
                    d,
                    allplan,
                    split,
                    name,
                    {k: losses(w, y)[:, 1:] for k, w in scores.items()},
                    ["brier", "nll"],
                    "soft",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechainhybrid.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
