"""Simultaneous fixed-forecast bands across the seven longer side horizons. Delete favorable series."""

import numpy as np
import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, store
from crocoiteeuclasebraidfit16 import data
from crocoiteeuclaseweftinfluence16 import forecasts


def main():

    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    p = read("long", store)
    g = read("grid", store)
    ids, rev, count = np.unique(r, return_inverse=True, return_counts=True)
    series, group, num = np.unique(d.series.to_numpy()[ids], return_inverse=True, return_counts=True)
    w = np.random.default_rng(259).multinomial(len(series), np.ones(len(series)) / len(series), size=10000)
    rows = []
    for k, _, warp in forecasts(b, src):
        sec = [4, 5, 6, 8, 12, 20, 40]
        corr = np.column_stack([p[k + str(t) + "side"] - g[k + "nowdirect"] for t in sec])
        base = warp[:, None]
        pred = (base + 0.5 * corr).clip(0, 1)
        diff = (pred - y[:, None]) ** 2 - (base - y[:, None]) ** 2
        loss = np.zeros((len(series), len(sec)))
        np.add.at(loss, group[rev], diff / count[rev, None])
        avg = loss.sum(0) / len(ids)
        boot = (w @ loss) / (w @ num)[:, None]
        sd = boot.std(0)
        q = np.quantile(np.max(np.abs((boot - avg) / sd), axis=1), 0.95)
        for j, t in enumerate(sec):
            order = np.argsort(loss[:, j])
            row = dict(
                split=k[:-1],
                seconds=t,
                difference=avg[j],
                low=avg[j] - q * sd[j],
                high=avg[j] + q * sd[j],
                improve=(loss[:, j] < 0).sum(),
                total=len(series),
            )
            for m in [1, 3, 5, 10]:
                ix = order[m:]
                row["remove" + str(m)] = loss[ix, j].sum() / num[ix].sum()
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
