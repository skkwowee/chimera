"""Fixed thresholds and retrospective equal coverage. One first crossing per round."""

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
    ids = np.unique(r[keep])
    series, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
    mult = np.random.default_rng(5749).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
    for k, _, _ in folds(b, o["src"][i]):
        ref = {}
        for name in ["now", "pair", "shape", "cover", "all"]:
            for model in ["reply", "late", "joint10", "joint100"]:
                prob = p[k + name + model]
                peak = np.zeros(len(d))
                np.maximum.at(peak, r[keep], prob[keep])
                for budget in [83, 166, 225, 0]:
                    cut = np.sort(peak[ids])[-budget] if budget else (0.20 if model == "reply" else 0.10)
                    ix = np.flatnonzero(keep & (prob >= cut))
                    order = ix[np.lexsort((j[ix], -prob[ix], tick[ix], r[ix]))]
                    a = order[np.unique(r[order], return_index=True)[1]]
                    hit = a[h["late"][a]]
                    if budget:
                        assert len(a) == budget
                    by = np.zeros(len(d))
                    by[r[hit]] = 1
                    if name == "now" and model == "reply":
                        ref[budget] = by
                    diff = by[ids] - ref[budget][ids]
                    lo, hi = np.quantile(mult @ np.bincount(group, weights=diff), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            name=name,
                            model=model,
                            budget=budget,
                            cut=cut,
                            calls=len(a),
                            hits=len(hit),
                            late=sum(f["reply"][a]) - len(hit),
                            safe=h["safe"][hit].sum(),
                            false=len(a) - len(hit),
                            pred=prob[a].mean() if model != "reply" else None,
                            rate=len(hit) / len(a),
                            median=np.median(h["delay"][hit]) / 64,
                            difference=diff.sum(),
                            low=lo,
                            high=hi,
                        )
                    )
                    if budget == 166 and k == "strict_" and model == "joint100" and name == "now":
                        for z in hit[:5]:
                            print(r[z], tick[z], lag[z], o["u"][i[z]], j[z], prob[z], h["delay"][z], h["safe"][z])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidcalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
