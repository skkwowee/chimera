"""One spectator alert per core round, before either death. Score name and complete three-player chain."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclasetwillstate16 import store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", filament)
    rows = []

    a = read("rescue", store)
    s = read("state", store)
    z = read("named", store)
    order = read("order", store)
    p = read("pair", filament)
    valid = a["pair"] < len(p["i"])
    e = a["pair"][valid]
    i = p["i"][e]
    j = a["j"][valid]
    event = s["reply"][: len(r)]
    y = a["y"][valid]
    for k, _, _ in forecasts(b, src):
        w = order[k + "short"] + order[k + "long"]
        for tag in ["now", "nav", "swap", "sound"]:
            raw = z[k + tag].astype(float)
            prob = raw / np.bincount(e, weights=raw)[e].clip(1)
            chain = prob * w[e]
            total = np.bincount(i * 10 + j, weights=chain, minlength=len(r) * 10).reshape(-1, 10)
            for name in ["player", "chain"]:
                if name == "player":
                    p0 = total.max(1)
                    slot = total.argmax(1)
                    truth = event & (s["responder"][: len(r)] == slot)
                    cuts = [0.03, 0.05, 0.07, 0.10, 0.15]
                else:
                    ix = np.zeros(len(r), int)
                    p0 = np.zeros(len(r))
                    np.maximum.at(p0, i, chain)
                    best = np.flatnonzero(chain == p0[i])
                    ix[i[best]] = best
                    truth = (p0 > 0) & y[ix]
                    cuts = [0.02, 0.04, 0.06, 0.08, 0.10]
                for cut in cuts:
                    ids = np.flatnonzero(p0 >= cut)
                    if not len(ids):
                        continue
                    order0 = ids[np.lexsort((n["tick"][ids], r[ids]))]
                    calls = order0[np.unique(r[order0], return_index=True)[1]]
                    hits = calls[truth[calls]]
                    dt = (f["dt"][hits] + s["delay"][hits]) / 64
                    series, g = np.unique(d.series.to_numpy()[r[calls]], return_inverse=True)
                    mult = np.random.default_rng(129).multinomial(
                        len(series), np.ones(len(series)) / len(series), size=2500
                    )
                    lo, hi = np.quantile(
                        mult @ np.bincount(g, weights=truth[calls]) / (mult @ np.bincount(g)), [0.025, 0.975]
                    )
                    rows.append(
                        dict(
                            split=k[:-1],
                            model=tag,
                            target=name,
                            cut=cut,
                            eligible=len(np.unique(r)),
                            possible=len(np.unique(r[event])),
                            calls=len(calls),
                            hits=len(hits),
                            false=len(calls) - len(hits),
                            pred=p0[calls].mean(),
                            obs=truth[calls].mean(),
                            low=lo,
                            high=hi,
                            first=np.median(f["dt"][hits]) / 64 if len(hits) else None,
                            reply=np.median(dt) if len(dt) else None,
                            second=sum(f["dt"][hits] >= 64),
                        )
                    )
                    if k == "strict_" and tag == "now" and name == "chain" and cut == 0.06:
                        for c in calls:
                            b0 = ix[c]
                            print(
                                r[c],
                                n["tick"][c],
                                p["u"][e[b0]],
                                p["v"][e[b0]],
                                j[b0],
                                round(p0[c], 3),
                                truth[c],
                                f["dt"][c],
                                s["delay"][c],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetwillalerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
