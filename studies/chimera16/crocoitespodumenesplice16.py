"""Replace one conditional at a time, preserving a normalized forecast."""

import numpy as np
import pandas as pd
from crocoitespodumenecompare16 import (
    BRANCH,
    FILE,
    NET,
    OUT,
    branch_cost,
    development,
    models,
    sample,
    score,
    tensors,
    units,
)
from crocoitespodumenetree16 import decode


def parts(v):
    h, m = tensors(v)
    return h / m.clip(1e-12)


def splice(p, tree):
    x = parts(p)
    y = parts(tree)
    np.testing.assert_allclose(decode(x), p, atol=1e-7)
    out = dict(flat=p, tree=tree)
    for k, cols in dict(engage=[0], decisive=[1], winner=[2], returning=[3], both=[1, 3]).items():
        c = x.copy()
        c[:, cols] = y[:, cols]
        out[k] = decode(c)
    return out


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        q, s, y = a["q"], a["s"], a["y"]
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0))
        selected = units(meta, q, dict(engaged=y[:, 7] > 0))
        for split in ("strict", "teams", "maps"):
            pp = models(a, b, split)
            for panel, f, t in (
                ("original", "flat", "full"),
                ("repeat", "flat2", "replica"),
                ("average", "flats", "trees"),
            ):
                p = splice(pp[f], pp[t])
                costs = {k: branch_cost(y, v) for k, v in p.items()}
                score(rows, d, groups, split, panel, costs, BRANCH, "flat")
                match = {k: ((parts(p[k])[:, 1] - y[:, :3].sum(1)) ** 2)[:, None] for k in ("flat", "tree")}
                score(rows, d, selected, split, panel, match, ["decisive"], "flat")
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenesplice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
