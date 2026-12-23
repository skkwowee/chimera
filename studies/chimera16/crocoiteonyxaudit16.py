"""Round-balanced per-candidate and per-lane Brier, with replacement rank."""

import numpy as np
import pandas as pd
from crocoiteonyxpair16 import FILE, NAMES, OWNER, development, sample
from crocoiteonyxscore16 import OUT, plans, score, units


def best(p, i):
    order = np.lexsort((-p, i))
    return order[np.unique(i[order], return_index=True)[1]]


def pool(p, i):
    top = best(p, i)
    return np.c_[
        np.bincount(i, weights=p).clip(0, 1),
        1 - np.exp(np.bincount(i, weights=np.log1p(-p.clip(0, 1 - 1e-10)))),
        p[top],
    ]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OWNER) as b:
        for k in ("q", "s", "w"):
            np.testing.assert_array_equal(a[k], b[k])
        i = a["i"]
        q = a["q"][i]
        r = z["r"][a["s"]]
        groups = units(dict(r=r), q, dict(all=q >= 0, new=~a["ready"], defense=a["w"][i] >= 5))
        y = a["y"]
        target = b["y"][:, 4]
        mark = units(dict(r=r), a["q"], dict(taken=target > 0, fresh=(target > 0) & ~a["backup"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            leave = b[key + "full"][:, 3]
            price = {k: (p - y) ** 2 for k, p in pp.items()}
            score(rows, d, groups, split, "pair", price, NAMES, "full")
            take = {k: p[:, 3] for k, p in pp.items()}
            take["product"] = leave[i] * pp["full"][:, 1]
            take["hold"] = pp["full"][:, 1]
            costs = {k: np.c_[1 - y[best(p, i), 3]] for k, p in take.items()}
            score(rows, d, mark, split, "rank", costs, ["miss"], "full")
            costs = dict(direct=(b[key + "full"][:, 4] - target)[:, None] ** 2)
            for k in ("full", "product"):
                v = pool(take[k], i)
                for j, name in enumerate(("sum", "independent", "top")):
                    costs[k + name] = (v[:, j] - target)[:, None] ** 2
            score(rows, d, plans(z, b), split, "lane", costs, ["relief"], "direct")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
