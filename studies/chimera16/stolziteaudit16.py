"""Stolzite. Compare explicit jeopardy to the existing roster marginal.
The latter includes deaths even when a plant completes. Track alerts
per round by first crossing. Lead is to death, without claiming plant intent.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from pyromorphitenet16 import FILE as OLD
from pyromorphitenet16 import SETS
from seranditescore16 import e
from stolzitescore16 import FILE, cohort, development, g, load, m, read


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    w = load(z)
    ix, y, b, panels, h = cohort(z, w, d)
    meta = d.iloc[b["r"]].reset_index(drop=True)
    lag = z["die"][ix, h]
    assert np.all(lag[y[:, 0] > 0] <= 128)
    rows = []
    with np.load(OLD) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            old = (f[split][ix, :32] @ SETS)[np.arange(len(ix)), h]
            new = arms[split + "_full"][:, 0]
            pts = dict(roster=old, full=new, mean=(old + new) / 2)
            err = {k: (p - y[:, 0]) ** 2 for k, p in pts.items()}
            for scope, i in panels.items():
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    "roster_vs",
                    ["full", "mean"],
                    np.stack([err["roster"][i]] * 2, 1),
                    np.stack([err["full"][i], err["mean"][i]], 1),
                )
                if scope not in ("all", "other", "still"):
                    continue
                for name, p in pts.items():
                    for cut in (0.25, 0.5, 0.75):
                        j = e.first_crossing(b, np.where(np.isin(np.arange(len(ix)), i), p, -1), cut)
                        if not len(j):
                            continue
                        hit = j[y[j, 0] > 0]
                        false = j[y[j, 0] == 0]
                        rows.append(
                            dict(
                                panel="calls",
                                split=split,
                                scope=scope,
                                design=name,
                                cut=cut,
                                n=len(j),
                                eligible=len(np.unique(b["r"][i])),
                                hits=len(hit),
                                false=len(false),
                                forecast=p[j].mean(),
                                observed=y[j, 0].mean(),
                                median_s=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                                beyond_half=(lag[hit] > 32).sum(),
                                plants=y[j, 1].sum(),
                                wins=y[j, 2].sum(),
                            )
                        )
                        if split == "strict" and scope == "all" and cut == 0.5:
                            for a in list(hit[lag[hit] > 32][:1]) + list(false[:1]):
                                r = meta.iloc[a]
                                print(
                                    name,
                                    r["pair"],
                                    r["map"],
                                    r["round"],
                                    b["t"][a],
                                    slot(b["u"][a]),
                                    slot(h[a]),
                                    p[a],
                                    lag[a],
                                    y[a],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "stolziteaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
