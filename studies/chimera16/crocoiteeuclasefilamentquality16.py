"""Name the two sides of the next qualifying kill without picking the winner, once per round."""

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
    i, u, v = p["i"], p["u"], p["v"]
    key = i * 100 + u * 10 + v
    rev = np.searchsorted(key, i * 100 + v * 10 + u)
    np.testing.assert_array_equal(key[rev], i * 100 + v * 10 + u)
    tick = n["tick"][i]
    many = np.bincount(i)[i] > 2
    for k, _, _ in forecasts(b, src):
        mass = f[k + "nowmass"]
        for tag in ["motion", "now", "wrong"]:
            prob = p[k + tag] * mass[i, 1 + (u >= 5).astype(int)]
            prob = prob + prob[rev]
            for scope, allow in [("choice", many), ("only", ~many)]:
                for cut in [0.55, 0.75, 0.85]:
                    ix = np.flatnonzero(allow & (u < 5) & (prob >= cut))
                    if not len(ix):
                        continue
                    order = ix[np.lexsort((v[ix], u[ix], -prob[ix], tick[ix], r[i[ix]]))]
                    a = order[np.unique(r[i[order]], return_index=True)[1]]
                    yes = p["y"][a] | p["y"][rev[a]]
                    hits = a[yes]
                    dt = f["dt"][i[hits]]
                    q = i[a]
                    active = f["state"][q] > 0
                    series, g = np.unique(d.series.to_numpy()[r[q]], return_inverse=True)
                    w = np.random.default_rng(23344).multinomial(
                        len(series), np.ones(len(series)) / len(series), size=2500
                    )
                    lo, hi = np.quantile((w @ np.bincount(g, weights=yes)) / (w @ np.bincount(g)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            model=tag,
                            cut=cut,
                            scope=scope,
                            rounds=len(np.unique(r[i[allow]])),
                            possible=len(np.unique(r[i[allow & p["y"]]])),
                            calls=len(a),
                            hits=len(hits),
                            false=len(a) - len(hits),
                            t_wins=p["y"][a].sum(),
                            ct_wins=p["y"][rev[a]].sum(),
                            absent=sum(~active),
                            half=sum(dt >= 32),
                            second=sum(dt >= 64),
                            two=sum(dt >= 128),
                            median=np.median(dt) / 64 if len(dt) else None,
                            pred=prob[a].mean(),
                            obs=yes.mean(),
                            low=lo,
                            high=hi,
                        )
                    )
                    if k == "strict_" and tag == "now" and cut == 0.75:
                        for z in a:
                            print(
                                scope,
                                r[i[z]],
                                tick[z],
                                u[z],
                                v[z],
                                round(prob[z], 3),
                                p["y"][z] | p["y"][rev[z]],
                                f["state"][i[z]],
                                f["a"][i[z]],
                                f["v"][i[z]],
                                f["dt"][i[z]],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentquality.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
