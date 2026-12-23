"""Split by helper's observed gun reports before forecasting the next.
Count quiet appearances even if a different rival became the target.
At alerts separate damage before a rival hit, same tick, and later.
"""

import numpy as np
import pandas as pd
from crocoitefirenet16 import FILE, k
from crocoitescore16 import development, e, g, labels, local, m, read, risks


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y, _, a, h = labels(z, bank)
    now = (100 * b["r"].astype(np.int64) + bank["helper"]) * 10**7 + b["t"]
    shots = k.events()["shot"]
    n = np.searchsorted(shots, now, side="right")
    gap = np.where(n > 0, now - shots[(n - 1).clip(0)], 999)
    target = np.eye(9)[y]
    actual = risks(target)[:, 1]
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split + "_full"]
        pred = risks(p)[:, 1]

        def loss(v):
            return np.c_[((v - target) ** 2).sum(1), (risks(v)[:, 1] - actual) ** 2]

        for scope, mask in dict(all=gap >= 0, quiet=gap > 32, recent=gap <= 32).items():
            for mode, i in [("all", np.flatnonzero(mask)), ("first", e.first_crossing(b, mask.astype(float), 0.5))]:
                for alt in ("direct", "survival", "base"):
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "damage",
                        split,
                        scope + "_" + mode,
                        alt + "_vs_full",
                        ["joint", "helper"],
                        loss(bank[split + "_" + alt])[i],
                        loss(p)[i],
                    )
            for cut in (0.5, 0.75):
                i = e.first_crossing(b, np.where(mask, pred, -1), cut)
                if not len(i):
                    continue
                t, r = h[i], a[i]
                good = t <= 64
                rows.append(
                    dict(
                        panel="order",
                        split=split,
                        scope=scope,
                        cut=cut,
                        n=len(i),
                        miss=(~good).sum(),
                        alone=(good & (r > 64)).sum(),
                        before=(good & (r <= 64) & (t < r)).sum(),
                        same=(good & (r == t)).sum(),
                        after=(good & (t > r)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefirequiet.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
