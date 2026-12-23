"""Compare exact responder and any return, with shared round weighting."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclasecoverfeed16 import NAMES, OUT, development, sample
from crocoiteeuclasecoverpeek16 import FILE


def aggregate(a, p):
    row = a["row"]
    n = len(a["q"])
    return -np.expm1(np.bincount(row, weights=np.log1p(-p.clip(0, 1 - 1e-10)), minlength=n))


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        s, q, row, y = a["s"], a["q"], a["row"], a["y"]
        m = dict(r=z["r"][s])
        groups = units(m, q[row], dict(all=row >= 0, unseen=~a["seen"]))
        actual = a["actual"][:, 1]
        deaths = units(m, q, dict(all=q >= 0, unseen=a["actual"][:, 4] == 0))
        cases = units(m, q, dict(returned=actual > 0))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (v - y) ** 2 for k, v in pp.items()}
            score(rows, d, groups, split, "responder", {k: p[:, :1] for k, p in costs.items()}, NAMES[:1], "full")
            score(
                rows,
                d,
                groups,
                split,
                "responder",
                {k: p[:, 1:] for k, p in costs.items() if k != "direct"},
                NAMES[1:],
                "full",
            )
            probs = {k: aggregate(a, p[:, 0]) for k, p in pp.items()}
            probs.update(fixed=np.full(len(q), 0.2), sight=0.15 + 0.30 * a["actual"][:, 4])
            score(
                rows,
                d,
                deaths,
                split,
                "death",
                {k: ((p - actual) ** 2)[:, None] for k, p in probs.items()},
                ["any"],
                "full",
            )
            rank = {}
            for name, v in pp.items():
                ix = np.lexsort((a["w"], -v[:, 0], row))
                best = ix[np.unique(row[ix], return_index=True)[1]]
                miss = np.ones(len(q))
                miss[row[best]] = 1 - y[best, 0]
                rank[name] = miss[:, None]
            score(rows, d, cases, split, "rank", rank, ["miss"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecovercross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
