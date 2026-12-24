"""Can a line-of-sight filter alone explain early calls? Compare first crossings at equal volume."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", store)
    rows = []

    from crocoiteeuclasefilamentfit16 import weave

    z = read("features", weave)
    p = read("pair", store)
    c = read("lead", store)
    a, bk = c["forward"], c["reverse"]
    i = p["i"][a]
    event = p["y"][a] | p["y"][bk]
    tick = n["tick"][i]
    blocked = ~z["now"][a, 4:6].astype(bool).any(1)
    far = np.maximum(z["now"][a, 0], z["now"][a, 1]) < 0.5
    ids = np.unique(r)
    series, g = np.unique(d.series.to_numpy()[ids], return_inverse=True)
    w = np.random.default_rng(3535).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
    for k, _, _ in forecasts(b, src):
        m = f[k + "nowmass"]
        total = p[k + "now"][a] * m[i, 1] + p[k + "now"][bk] * m[i, 2]
        for scope, allow in [("all", i >= 0), ("choice", np.bincount(i)[i] > 1)]:
            for lead in [32, 64]:
                yes = event & (f["dt"][i] >= lead)
                probs = dict(
                    raw=total, blocked=total * blocked, far=total * far, discount=total * np.where(blocked, 1, 0.33)
                )
                for tag in ["motion", "now", "old", "wrong", "help", "sound"]:
                    probs[tag] = total * c[k + tag + str(lead)]
                for count in [100, 200, 346]:
                    by = {}
                    cuts = {}
                    for name, q in probs.items():
                        peak = np.zeros(len(d))
                        np.maximum.at(peak, r[i[allow]], q[allow])
                        cut = np.sort(peak[ids])[-count]
                        assert cut > 0
                        ix = np.flatnonzero(allow & (q >= cut))
                        order = ix[np.lexsort((a[ix], -q[ix], tick[ix], r[i[ix]]))]
                        pick = order[np.unique(r[i[order]], return_index=True)[1]]
                        assert len(pick) == count
                        cuts[name] = cut
                        hits = pick[yes[pick]]
                        obs = np.zeros(len(d))
                        obs[r[i[hits]]] = 1
                        by[name] = obs[ids]
                    for name in probs:
                        diff = by["now"] - by[name]
                        lo, hi = np.quantile(w @ np.bincount(g, weights=diff), [0.025, 0.975])
                        rows.append(
                            dict(
                                split=k[:-1],
                                scope=scope,
                                lead=lead,
                                budget=count,
                                control=name,
                                cut=cuts[name],
                                now=by["now"].sum(),
                                other=by[name].sum(),
                                diff=diff.sum(),
                                low=lo,
                                high=hi,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentfilter.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
