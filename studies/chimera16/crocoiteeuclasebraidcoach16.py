"""First named return with survival. Evaluate fixed-cut replay alerts and print local examples."""

import numpy as np
import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, spool, store
from crocoiteeuclasebraidfit16 import data, folds


def main():
    b, d, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    h = read("data", store)
    p = read("fit", store)
    i, j = f["i"], f["j"]
    r = o["r"][i]
    lag = o["lag"][i]
    keep = o["core"][i] & (lag <= 32)
    rows = []

    tick = o["tick"][i]
    for k, _, _ in folds(b, o["src"][i]):
        for model in ["pair", "now", "cover", "wrong", "stale"]:
            prob = p[k + model + "safe"]
            for cut in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
                ix = np.flatnonzero(keep & (prob >= cut))
                if len(ix) == 0:
                    continue
                order = ix[np.lexsort((j[ix], -prob[ix], tick[ix], r[ix]))]
                a = order[np.unique(r[order], return_index=True)[1]]
                hit = a[h["safe"][a]]
                timing = h["delay"][hit]
                group = d.series.to_numpy()[r[a]]
                series, g = np.unique(group, return_inverse=True)
                w = np.random.default_rng(16642).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
                lo, hi = np.quantile((w @ np.bincount(g, weights=h["safe"][a])) / (w @ np.bincount(g)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        model=model,
                        cut=cut,
                        eligible=len(np.unique(r[keep])),
                        possible=len(np.unique(r[keep & h["safe"]])),
                        calls=len(a),
                        correct=len(hit),
                        false=len(a) - len(hit),
                        lost=sum(f["reply"][a]) - len(hit),
                        quarter=sum(timing >= 16),
                        half=sum(timing >= 32),
                        pred=prob[a].mean(),
                        obs=len(hit) / len(a),
                        low=lo,
                        high=hi,
                        median=np.median(timing) / 64 if len(hit) else None,
                    )
                )
                if model == "cover" and k == "strict_" and cut == 0.5:
                    for z in a:
                        print(
                            r[z],
                            tick[z],
                            lag[z],
                            o["u"][i[z]],
                            j[z],
                            round(prob[z], 3),
                            h["delay"][z],
                            f["reply"][z],
                            h["safe"][z],
                            h["lost"][z],
                            o["win"][i[z]],
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidcoach.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
