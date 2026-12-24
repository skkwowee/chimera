"""Earliest spectator alerts for a trade and an exact ordered engagement."""

import numpy as np
import pandas as pd
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurdata16 import OUT
from crocoiteeuclasespurfield16 import G, V, relay, store


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)

    r = n["r"]

    a = read("data")

    trade = a["trade"] > 0

    with np.load(store("field")) as field:
        i, j = field["i"], field["j"]
    g, v = G[j], V[j]
    reply = read("reply")
    net = read("choice")
    obs = reply["true"]

    def total(p):
        return np.bincount(i, weights=p)

    direct = read("direct")
    rows = []
    for split in SPLITS:
        k = split + "_"
        p = direct[k + "killcue"][i] * net[k + "view"]
        peak = np.zeros(len(r))
        np.maximum.at(peak, i, p)
        top = np.flatnonzero(p == peak[i])
        chosen = top[np.unique(i[top], return_index=True)[1]]
        forecasts = dict(
            trade=(total(p * reply[k + "sight"]), trade, a["trade"], [0.05, 0.1, 0.15, 0.2, 0.25]),
            pair=(peak, obs[chosen], a["kill"], [0.3, 0.5, 0.7, 0.8]),
        )
        for name, (prob, target, delay, cuts) in forecasts.items():
            for cut in cuts:
                sel = np.flatnonzero(prob >= cut)
                if not len(sel):
                    continue
                sel = sel[np.lexsort((n["tick"][sel], r[sel]))]
                h = sel[np.unique(r[sel], return_index=True)[1]]
                yes = h[target[h]]
                lead = delay[yes] / 64
                rows.append(
                    dict(
                        split=split,
                        name=name,
                        cut=cut,
                        eligible=len(np.unique(r)),
                        n=len(h),
                        positive=len(yes),
                        miss=len(h) - len(yes),
                        predicted=prob[h].mean(),
                        observed=target[h].mean(),
                        median=np.median(lead) if len(yes) else np.nan,
                        first=np.median(a["kill"][yes]) / 64 if len(yes) else np.nan,
                        early=(lead >= 0.5).sum(),
                    )
                )
                if split == "strict" and name == "trade" and cut == 0.15:
                    for u in [yes, h[~target[h]]]:
                        for t in u[:4]:
                            print(
                                r[t],
                                n["age"][t] / 64,
                                round(prob[t], 3),
                                g[chosen[t]],
                                v[chosen[t]],
                                *[a[z][t] for z in ("g", "v", "kill", "reply", "trade")],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespuralert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
