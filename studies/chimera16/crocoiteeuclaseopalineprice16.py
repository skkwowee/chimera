"""Hold spread and conditional count prices fixed. Score the shooter-tagged laws."""

import numpy as np
import pandas as pd
from crocoiteeuclaselarchprice16 import GALE
from crocoiteeuclaseopalinechain16 import MODES, path
from crocoiteeuclaseopalinescore16 import OUT, PRICE, SPLITS, TAIL, expit, load, losses, score, shift, terms, units


def prices(b, f, k):
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    grid = np.indices((6, 6)).reshape(2, -1).T
    c = terms(size[:, None], np.minimum(grid[None], size[:, None]), b["state"][:, 0, None], "count")
    x = f[k + "spread_count"]
    return expit(x[:, :1] + np.einsum("ijk,ik->ij", c, x[:, 1:]))


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    plan = units(dict(r=ids), r, dict(all=r >= 0, short=b["alive"].reshape(-1, 2, 5).sum(2).min(1) == 1))
    q, p = np.where(b["alive"])
    people = units(dict(r=ids), r[q], dict(players=q >= 0))
    grid = np.indices((6, 6)).reshape(2, -1).T
    y = b["y"].any(2).astype(float)
    count = y.reshape(-1, 2, 5).sum(2).astype(int) @ np.array([6, 1])
    net = grid[:, 1] - grid[:, 0]
    both = grid.min(1) > 0
    rows = []
    with np.load(path("chain")) as f, np.load(GALE) as gale, np.load(TAIL) as tail, np.load(PRICE) as price:
        for split in SPLITS:
            k = split + "_"
            table = prices(b, price, k)
            base = (f[k + "base"][:, 10:] * table).sum(1)
            costs = {}
            player = {}
            for name in MODES:
                a = f[k + name]
                pmf = a[:, 10:]
                pred = (pmf * table).sum(1)
                cap = shift(tail[k + "cap"], pred, base, 1)
                mist = shift(tail[k + "finish"], pred, base, 1)
                ref = shift(gale[k + "spread_scaled"], pred, base, 1)
                player[name] = losses(y[q, p], a[q, p])
                costs[name] = np.c_[
                    ((pmf - np.eye(36)[count]) ** 2).sum(1),
                    (pmf @ net - net[count]) ** 2,
                    (pmf @ both - both[count]) ** 2,
                    losses(b["win"], pred),
                    losses(b["win"], ref),
                    losses(b["win"], cap),
                    losses(b["win"], mist),
                ]
            for j in ("base", "up", "simple"):
                score(rows, d, people, split, "joint", player, ["death", "log"], j)
                score(
                    rows,
                    d,
                    plan if j == "base" else {"all": plan["all"]},
                    split,
                    "joint",
                    costs,
                    [
                        "counts",
                        "margin",
                        "both",
                        "priced",
                        "priced_log",
                        "gale",
                        "gale_log",
                        "cap",
                        "cap_log",
                        "mist",
                        "mist_log",
                    ],
                    j,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseopalineprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
