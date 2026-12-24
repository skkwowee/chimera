"""Stress-test the strongest exploratory adjustment by dropping favorable series."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclaseplywall16 import store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", filament)
    rows = []

    p = read("side", store)
    q = read("route", store)
    ids, rev, count = np.unique(r, return_inverse=True, return_counts=True)
    series, g, size = np.unique(d.series.to_numpy()[ids], return_inverse=True, return_counts=True)
    for k, _, warp in forecasts(b, src):
        inc = 1 - q[k + "focusmass"][:, 0]
        t = p[k + "duel" + "side"]
        mass = np.c_[1 - inc, inc * t, inc * (1 - t)]
        raw = f[k + "basemass"]
        direct = f[k + "basedirect"]
        price = f[k + "baseprice"]
        old = (warp + 0.5 * ((raw * price).sum(1) - direct)).clip(0.001, 0.999)
        new = (warp + 0.5 * ((mass * price).sum(1) - direct)).clip(0.001, 0.999)
        for ref, z in [("warp", warp.clip(0.001, 0.999)), ("route", old)]:
            gain = np.bincount(g[rev], weights=((new - y) ** 2 - (z - y) ** 2) / count[rev])
            for m in [0, 1, 3, 5, 10]:
                keep = np.argsort(gain)[m:]
                rows.append(
                    dict(
                        split=k[:-1],
                        reference=ref,
                        removed=m,
                        improved=sum(gain[keep] < 0),
                        series=len(keep),
                        rounds=size[keep].sum(),
                        difference=gain[keep].sum() / size[keep].sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplydelete.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
