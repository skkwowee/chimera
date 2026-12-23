"""After a kill, select at most one likely responder. Strict replay use."""

import numpy as np
import pandas as pd
from crocoiteeuclasecoveranswer16 import OUT, aggregate
from crocoiteeuclasecoverpeek16 import FILE


def main():
    rows = []
    with np.load(FILE) as a:
        row, w, y = a["row"], a["w"], a["y"]
        n = len(a["q"])
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "quick", "none", "freeze"):
                p = a[split + "_" + mode][:, 0].astype(float)
                ix = np.lexsort((w, -p, row))
                top = ix[np.unique(row[ix], return_index=True)[1]]
                any_p = aggregate(a, p)
                for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                    sel = top[p[top] >= cut]
                    if not len(sel):
                        continue
                    hit = sel[y[sel, 0] > 0]
                    death = row[sel]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(sel),
                            coverage=len(sel) / n,
                            hits=len(hit),
                            false_alerts=len(sel) - len(hit),
                            forecast=p[sel].mean(),
                            observed=len(hit) / len(sel),
                            median_seconds=np.median(a["kill"][hit]) / 64 if len(hit) else np.nan,
                            any_forecast=any_p[death].mean(),
                            any_observed=a["actual"][death, 1].mean(),
                            damage=y[sel, 1].sum(),
                            seen=a["seen"][sel].sum(),
                        )
                    )
                    if split == "strict" and mode == "full" and cut == 0.3:
                        for sub in (hit, sel[y[sel, 0] == 0]):
                            for k in sub[:3]:
                                print(
                                    row[k], w[k], p[k], a["seen"][k], a["kill"][k], a["hit"][k], a["actual"][row[k], 1]
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecovercomment.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
