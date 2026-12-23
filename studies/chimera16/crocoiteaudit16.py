"""Crocoite. Replay-only prospective paired clock alerts."""

import numpy as np
import pandas as pd
from crocoiteequip16 import FILE
from crocoitescore16 import development, e, g, labels, local, m, read, risks
from johannseniteaudit16 import slot


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y, state, a, h = labels(z, bank)
    actual = risks(np.eye(9)[y])
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "weapons", "full"):
            p = risks(bank[split + "_" + name])
            for j, endpoint in (
                (1, "help"),
                (2, "both"),
                (3, "only_help"),
                (5, "help_early_hurt_late"),
                (6, "hurt_early_help_late"),
            ):
                for cut in (0.1, 0.25, 0.5, 0.75):
                    i = e.first_crossing(b, p[:, j], cut)
                    if not len(i):
                        continue
                    good = i[actual[i, j] > 0]
                    bad = i[actual[i, j] == 0]
                    lag = h if j in (1, 3) else np.maximum(h, a)
                    rows.append(
                        dict(
                            split=split,
                            design=name,
                            endpoint=endpoint,
                            cut=cut,
                            n=len(i),
                            eligible=len(np.unique(b["r"])),
                            hits=len(good),
                            false=len(bad),
                            forecast=p[i, j].mean(),
                            observed=actual[i, j].mean(),
                            median_s=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and name == "weapons" and j == 1 and cut == 0.75:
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
                                p[q, j],
                                a[q],
                                h[q],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
