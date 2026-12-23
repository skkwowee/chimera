"""Fixed shrinkage diagnostics after observing overconfidence in development."""

import numpy as np
import pandas as pd
from crocoiteeuclasecoveranswer16 import FILE, OUT, development, sample, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q, s, row, y = a["q"], a["s"], a["row"], a["y"][:, 0]
        for split in ("strict", "teams", "maps"):
            p = a[split + "_full"][:, 0].astype(float)
            ix = np.lexsort((a["w"], -p, row))
            ix = ix[np.unique(row[ix], return_index=True)[1]]
            for label, sel in (("all", ix), ("alert", ix[p[ix] >= 0.3])):
                groups = units(dict(r=z["r"][s]), q[row[sel]], dict(top=sel >= 0))
                rates = dict(
                    full=p,
                    shrink=0.75 * p + 0.25 * 0.05,
                    half=0.5 * p + 0.5 * 0.05,
                    distance=a[split + "_distance"][:, 0],
                    blend=0.5 * (p + a[split + "_distance"][:, 0]),
                )
                start = len(rows)
                score(
                    rows,
                    d,
                    groups,
                    split,
                    label,
                    {k: ((v[sel] - y[sel]) ** 2)[:, None] for k, v in rates.items()},
                    ["return"],
                    "full",
                )
                for rec in rows[start:]:
                    rec["pred"] = rates[rec["design"].split("_vs_")[0]][sel].mean()
                    rec["actual"] = y[sel].mean()
                    rec["n_flags"] = len(sel)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecovercal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
