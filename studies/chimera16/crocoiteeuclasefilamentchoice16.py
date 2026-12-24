"""Name a pair with enough warning. Hold the call budget fixed without inspecting outcomes."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", store)
    rows = []

    p = read("pair", store)
    c = read("lead", store)
    a, bk = c["forward"], c["reverse"]
    i = p["i"][a]
    event = p["y"][a] | p["y"][bk]
    tick = n["tick"][i]
    from crocoiteeuclasefilamentfit16 import weave

    z = read("features", weave)
    choice = np.bincount(i)[i] > 1
    blocked = ~z["now"][a, 4:6].astype(bool).any(1)
    ids = np.unique(r)
    series, g = np.unique(d.series.to_numpy()[ids], return_inverse=True)
    w = np.random.default_rng(24246).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
    for k, _, _ in forecasts(b, src):
        m = f[k + "nowmass"]
        total = p[k + "now"][a] * m[i, 1] + p[k + "now"][bk] * m[i, 2]
        ref = {}
        for scope, allow in [("choice", choice), ("blocked", choice & blocked), ("open", choice & ~blocked)]:
            eligible = np.unique(r[i[allow]])
            for lead in [64]:
                yes = event & (f["dt"][i] >= lead)
                for tag in ["raw", "motion", "now", "old", "wrong", "help", "sound"]:
                    q = total if tag == "raw" else total * c[k + tag + str(lead)]
                    for count in [50, 100, 200, 0]:
                        peak = np.zeros(len(d))
                        np.maximum.at(peak, r[i[allow]], q[allow])
                        if count > len(eligible):
                            continue
                        cut = np.sort(peak[eligible])[-count] if count else (0.75 if tag == "raw" else 0.30)
                        ix = np.flatnonzero(allow & (q >= cut))
                        if not len(ix):
                            continue
                        order = ix[np.lexsort((a[ix], -q[ix], tick[ix], r[i[ix]]))]
                        pick = order[np.unique(r[i[order]], return_index=True)[1]]
                        if count:
                            assert len(pick) == count
                        hits = pick[yes[pick]]
                        by = np.zeros(len(d))
                        by[r[i[hits]]] = 1
                        if tag == "raw":
                            ref[count] = by
                        diff = by[ids] - ref[count][ids]
                        lo, hi = np.quantile(w @ np.bincount(g, weights=diff), [0.025, 0.975])
                        rows.append(
                            dict(
                                split=k[:-1],
                                lead=lead,
                                model=tag,
                                budget=count,
                                cut=cut,
                                scope=scope,
                                eligible=len(eligible),
                                possible=len(np.unique(r[i[yes & allow]])),
                                calls=len(pick),
                                hits=len(hits),
                                false=len(pick) - len(hits),
                                late=sum(event[pick]) - len(hits),
                                median=np.median(f["dt"][i[hits]]) / 64 if len(hits) else None,
                                pred=q[pick].mean() if tag != "raw" else None,
                                obs=yes[pick].mean(),
                                difference=diff.sum(),
                                low=lo,
                                high=hi,
                            )
                        )
                        if lead == 64 and tag == "now" and k == "strict_" and count == 0:
                            for z in pick:
                                print(
                                    scope,
                                    r[i[z]],
                                    tick[z],
                                    p["u"][a[z]],
                                    p["v"][a[z]],
                                    round(q[z], 3),
                                    event[z],
                                    f["dt"][i[z]],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentchoice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
