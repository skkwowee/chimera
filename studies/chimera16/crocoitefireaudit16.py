"""Forecast first reports and damage for helpers with a quiet history.
Use first crossing among qualifying trios in each round.
"""

import numpy as np
import pandas as pd
from crocoitefirenet16 import FILE, k, reports
from crocoitescore16 import development, e, g, labels, local, m, read, risks
from johannseniteaudit16 import slot


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y, _, a, h = labels(z, bank)
    s, o, u = reports(z, bank, "full")
    now = (100 * b["r"].astype(np.int64) + bank["helper"]) * 10**7 + b["t"]
    shots = k.events()["shot"]
    n = np.searchsorted(shots, now, side="right")
    gap = np.where(n > 0, now - shots[(n - 1).clip(0)], 999)
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name, target, lag in (("report", s, u), ("full", y, h), ("direct", y, h)):
            pred = risks(bank[split + "_" + name])[:, 1]
            actual = risks(np.eye(9)[target])[:, 1]
            for scope, mask in dict(all=gap >= 0, quiet=gap > 32, recent=gap <= 32).items():
                for cut in (0, 0.25, 0.5, 0.75, 0.9):
                    i = e.first_crossing(b, np.where(mask, pred, -1), cut)
                    if not len(i):
                        continue
                    assert mask[i].all()
                    good = i[actual[i] > 0]
                    bad = i[actual[i] == 0]
                    rows.append(
                        dict(
                            split=split,
                            design=name,
                            scope=scope,
                            cut=cut,
                            n=len(i),
                            eligible=len(np.unique(b["r"][mask])),
                            hits=len(good),
                            false=len(bad),
                            forecast=pred[i].mean(),
                            observed=actual[i].mean(),
                            median_s=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and scope == "quiet" and name == "full" and cut == 0.75:
                        for q in list(good[:2]) + list(bad[:2]):
                            r = meta.iloc[q]
                            print(
                                r["pair"],
                                r["map"],
                                r["round"],
                                b["t"][q],
                                slot(bank["player"][q]),
                                slot(bank["helper"][q]),
                                slot(bank["rival"][q]),
                                pred[q],
                                u[q],
                                h[q],
                                a[q],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefireaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
