"""Remove the most favorable series for each fixed correction, with no refitting."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", store)
    rows = []

    ids, rev, count = np.unique(r, return_inverse=True, return_counts=True)
    series, group, size = np.unique(d.series.to_numpy()[ids], return_inverse=True, return_counts=True)
    for k, _, warp in forecasts(b, src):
        base = (warp.clip(0.001, 0.999) - y) ** 2
        for name in ["base", "now"]:
            integrated = (f[k + name + "mass"] * f[k + name + "price"]).sum(1)
            pred = (warp + 0.5 * (integrated - f[k + name + "direct"])).clip(0.001, 0.999)
            err = (pred - y) ** 2 - base
            summed = np.bincount(group[rev], weights=err / count[rev])
            order = np.argsort(summed)
            for cut in [0, 1, 3, 5, 10]:
                take = order[cut:]
                rows.append(
                    dict(
                        split=k[:-1],
                        model=name,
                        drop=cut,
                        series=len(take),
                        rounds=size[take].sum(),
                        improve=sum(summed[take] < 0),
                        difference=summed[take].sum() / size[take].sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentdelete.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
