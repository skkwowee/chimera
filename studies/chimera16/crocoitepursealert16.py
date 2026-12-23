"""First eligible risk flag per round. Slices applied only after
selection. All C4 and enemy state overlays are spectator-only."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitepursebag16 import FILE as BAG
from crocoitepursecover16 import FILE, labels, sample


def main():
    z = sample()
    a = labels(z, 256)
    rows = []
    with np.load(FILE) as f, np.load(BAG) as b:
        q, w, s, y = [f[k] for k in ("q", "w", "s", "y")]
        np.testing.assert_array_equal(s, b["s"])
        u = s[q]
        tick = z["t"][u]
        r = z["r"][u]
        exposed = z["view"][u, 3, :, w].any(1)
        masks = dict(
            all=q >= 0,
            exposed=exposed,
            screened=~exposed,
            carrier=b["held"][q, w, 0],
            killer=z["p"][u] == w,
            other=z["p"][u] != w,
        )
        lag = np.where(y[:, 1] > 0, a["lag"][q], np.where(y[:, 2] > 0, a["nxt"][q], 999))
        for split in ("strict", "teams", "maps"):
            v = f[split + "_full"][:, 0]
            j = np.flatnonzero(v >= 0.45)
            j = j[np.lexsort((w[j], -v[j], tick[j], r[j]))]
            g = j[np.unique(r[j], return_index=True)[1]]
            for scope, ok in masks.items():
                group = g[ok[g]]
                hit = group[lag[group] < 999]
                if not len(hit):
                    continue
                rows.append(
                    dict(
                        scope=scope,
                        split=split,
                        n=len(group),
                        hits=len(hit),
                        observed=len(hit) / len(group),
                        expected=v[group].mean(),
                        lead=np.median(lag[hit]),
                        early=(lag[hit] >= 32).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepursealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
