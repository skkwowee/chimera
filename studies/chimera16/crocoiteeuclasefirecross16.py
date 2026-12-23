"""Attribute within-team cross terms to disjoint teammate pairs.
These products combine bias and covariance. Groups use clock-time inputs only."""

import numpy as np
import pandas as pd
from crocoiteeuclasefiregate16 import FILE, GRID, HISTORY, NET, OUT, development, forecasts, sample, score, units


def partition(hp, shot, watch):
    idx = np.arange(10)
    mates = (idx[:, None] // 5 == idx // 5) & (idx[:, None] < idx)
    live = hp > 0
    i, j = np.where(mates)
    valid = live[:, i] & live[:, j]
    count = shot[:, i].astype(int) + shot[:, j]
    shared = (watch[:, i] & watch[:, j]).any(2)
    return (
        i,
        j,
        dict(
            neither=valid & (count == 0),
            one=valid & (count == 1),
            both=valid & (count == 2),
            shared=valid & shared,
            apart=valid & ~shared,
        ),
    )


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(HISTORY) as h:
        q = a["q"]
        t, u, v = b["t"], b["u"], b["v"]
        hp = a["hp"]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0))
        truth = a["actual"]
        watch = np.zeros((len(q), 10, 10), bool)
        watch[t[:, None], u[:, None], v] = b["x"][:, :, [18, 24, 30, 36, 59, 65, 71, 77]].any(2)
        for split in ("strict", "teams", "maps"):
            pp, shot = forecasts(a, b, f, h, split + "_")
            flags = np.zeros_like(hp, dtype=bool)
            flags[t, u] = shot
            i, j, masks = partition(hp, flags, watch)
            costs = {}
            for mode, w in pp.items():
                err = w - truth
                terms = 2 * err[:, i] * err[:, j]
                c = np.column_stack([(terms * x).sum(1) for x in masks.values()])
                np.testing.assert_allclose(c[:, :3].sum(1), c[:, 3:].sum(1), atol=1e-9)
                np.testing.assert_allclose(c[:, :3].sum(1), terms.sum(1), atol=1e-9)
                costs[mode] = c
            score(rows, d, groups, split, "cross", costs, list(masks), "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefirecross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
