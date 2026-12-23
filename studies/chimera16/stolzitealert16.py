"""Stolzite. How often does a carrier warning leave half a second?
First crossing in each eligible round, without censoring early deaths.
No future fact is used to decide whether to flag. Evaluate named and
anonymous predictions separately on their own alert populations.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from seranditescore16 import e
from stolzitebranch16 import FILE
from stolzitescore16 import cohort, development, g, load, m, read


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    ix, y, b, panels, h = cohort(z, load(z), d)
    meta = d.iloc[b["r"]].reset_index(drop=True)
    lag = z["die"][ix, h]
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "flat", "full"):
            p = bank[split + "_" + name][:, 0]
            for scope, mask in dict(
                all=np.ones(len(h), bool),
                carrier=h == b["u"],
                defender=b["u"] >= 5,
                escort=(b["u"] < 5) & (h != b["u"]),
            ).items():
                for cut in (0.3, 0.5, 0.7):
                    j = e.first_crossing(b, np.where(mask, p, -1), cut)
                    if not len(j):
                        continue
                    hit = j[y[j, 0] > 0]
                    usable = hit[lag[hit] >= 32]
                    false = j[y[j, 0] == 0]
                    rows.append(
                        dict(
                            split=split,
                            design=name,
                            scope=scope,
                            cut=cut,
                            n=len(j),
                            eligible=len(np.unique(b["r"][mask])),
                            hits=len(hit),
                            false=len(false),
                            forecast=p[j].mean(),
                            observed=y[j, 0].mean(),
                            median_s=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                            half_second=len(usable),
                            plants=y[j, 1].sum(),
                            wins=y[j, 2].sum(),
                        )
                    )
                    if split == "strict" and name == "full" and cut == 0.5 and scope == "escort":
                        for a in list(usable[:2]) + list(false[:2]):
                            r = meta.iloc[a]
                            print(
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
    pd.DataFrame(rows).to_csv(m.OUT / "stolzitealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
