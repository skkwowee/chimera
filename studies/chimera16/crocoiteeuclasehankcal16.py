"""One-to-eight-second pair timing reliability for fixed raw filters and a probability mixture."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, read, store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    from crocoiteeuclasehankoptions16 import inputs

    p, m, f, options = inputs()
    i = p["i"]

    choice = np.bincount(i) > 1
    rows = []

    z = read("race", store)
    tick = n["tick"][i]
    rnd = r[i]
    mask = choice[i]
    for k, _, _ in forecasts(b, src):
        opts = dict(options(k))
        opts["contact"] = z[k + "contactchain"][i] * p[k + "now"]
        opts["combo"] = 0.5 * (opts["contact"] + opts["lead"])
        for tag in ["lead", "far", "blocked", "mix", "contact", "combo"]:
            prob = opts[tag]
            for cut in [0.3, 0.4, 0.5, 0.6]:
                ix = np.flatnonzero(mask & (prob >= cut))
                if not len(ix):
                    continue
                order = ix[np.lexsort((ix, -prob[ix], tick[ix], rnd[ix]))]
                pick = order[np.unique(rnd[order], return_index=True)[1]]
                yes = p["y"][pick]
                hit = pick[yes]
                dt = f["dt"][i[hit]] / 64
                series, group = np.unique(d.series.to_numpy()[rnd[pick]], return_inverse=True)
                w = np.random.default_rng(318).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
                lo, hi = np.quantile((w @ np.bincount(group, weights=yes)) / (w @ np.bincount(group)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        design=tag,
                        cut=cut,
                        eligible=len(np.unique(rnd[mask])),
                        calls=len(pick),
                        hits=len(hit),
                        false=len(pick) - len(hit),
                        late=sum(p["event"][pick]) - len(hit),
                        median=np.median(dt) if len(dt) else None,
                        pred=prob[pick].mean(),
                        observed=yes.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehankcal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
