"""Score directed combat forecasts and rank the likeliest pair per round."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitelapisnet16 import FILE, NAMES, development, sample


def top(p, q, ok):
    ids = np.flatnonzero(ok)
    order = ids[np.lexsort((-p[ids], q[ids]))]
    return order[np.unique(q[order], return_index=True)[1]]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q = a["q"]
        s = a["s"]
        y = a["y"]
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, unseen=~a["visible"], defend=a["v"] >= 5))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            ids = [4, 5, 6, 7, 8, 9, 10, 13]
            score(
                rows,
                d,
                groups,
                split,
                "aux",
                {k: (pp[k][:, ids] - y[:, ids]) ** 2 for k in ("full", "direct")},
                [NAMES[i] for i in ids],
                "full",
            )
            del pp["direct"]
            score(rows, d, groups, split, "pairs", {k: (p - y) ** 2 for k, p in pp.items()}, NAMES, "full")
            for scope, mask in (("all", q >= 0), ("unseen", ~a["visible"])):

                def loss(p, mask=mask):
                    return np.column_stack([1 - y[top(p[:, j], q, mask), j] for j in range(len(NAMES))])

                cost = {k: loss(p) for k, p in pp.items()}
                idx = np.unique(q[mask])
                table = units(meta, idx, {scope: idx >= 0})
                score(rows, d, table, split, "miss", cost, NAMES, "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapisscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
