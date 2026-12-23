"""Aggregate teammate forecasts to one opening-killer risk. A killer
can die at most once, so compare summation with the shared target."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitehambergiteroute16 import FILE, LOCAL, NAMES, development, sample


def pack(p):
    def block(j):
        return p[:, j].reshape(-1, 4)

    def total(j):
        return block(j).sum(1).clip(0, 1)

    return np.c_[total(1), block(12).mean(1), total(3), total(4), block(2).sum(1), block(0).sum(1)]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(LOCAL) as b:
        for k in ("s", "q", "u"):
            np.testing.assert_array_equal(a[k], b[k])
        s = a["s"]
        q = a["q"]
        y = a["y"]
        truth = pack(y)
        np.testing.assert_array_equal(truth[:, 0], truth[:, 1])
        meta = dict(r=z["r"][s])
        actors = units(meta, q, dict(all=q >= 0))
        groups = units(meta, np.arange(len(s)), dict(all=s >= 0))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (p - y) ** 2 for k, p in pp.items()}
            direct = costs.pop("direct")
            score(rows, d, actors, split, "actor", costs, NAMES, "full")
            score(
                rows,
                d,
                actors,
                split,
                "transfer",
                dict(full=costs["full"][:, :7], direct=direct[:, :7]),
                NAMES[:7],
                "full",
            )
            board = {k: pack(p) for k, p in pp.items()}
            score(
                rows,
                d,
                groups,
                split,
                "team",
                {k: (p - truth) ** 2 for k, p in board.items()},
                ["sum", "shared", "trade", "safe", "loss_count", "hit_count"],
                "full",
            )
            risk = dict(sum=board["full"][:, 0], shared=board["full"][:, 1], blend=board["full"][:, :2].mean(1))
            for mode in ("self", "relay", "combined", "spectator", "sound"):
                risk[mode] = b[key + mode][:, :, 4].mean(1).reshape(-1, 4).sum(1).clip(0, 1)
            score(
                rows,
                d,
                groups,
                split,
                "survival",
                {k: (p - truth[:, 0])[:, None] ** 2 for k, p in risk.items()},
                ["death"],
                "sum",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
