"""Score one spectator call per round. Denominator includes all scheduled core rounds."""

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
    tick = n["tick"][i]
    for k, _, _ in forecasts(b, src):
        mass = f[k + "nowmass"]
        for tag in ["motion", "now", "wrong", "help", "sound"]:
            prob = p[k + tag] * mass[i, 1 + (u >= 5).astype(int)]
            for cut in [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]:
                ix = np.flatnonzero(prob >= cut)
                if not len(ix):
                    continue
                order = ix[np.lexsort((v[ix], u[ix], -prob[ix], tick[ix], r[i[ix]]))]
                a = order[np.unique(r[i[order]], return_index=True)[1]]
                yes = p["y"][a]
                hits = a[yes]
                dt = f["dt"][i[hits]]
                q = i[a]
                active = f["state"][q] > 0
                actor = (f["a"][q] == u[a]) & active
                victim = (f["v"][q] == v[a]) & active
                series, g = np.unique(d.series.to_numpy()[r[q]], return_inverse=True)
                w = np.random.default_rng(23344).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
                lo, hi = np.quantile((w @ np.bincount(g, weights=yes)) / (w @ np.bincount(g)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        model=tag,
                        cut=cut,
                        rounds=len(np.unique(r)),
                        possible=len(np.unique(r[f["state"] > 0])),
                        calls=len(a),
                        hits=len(hits),
                        false=len(a) - len(hits),
                        actor=actor.sum(),
                        victim=victim.sum(),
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
                if k == "strict_" and tag == "now" and cut == 0.45:
                    for z in a:
                        print(
                            r[i[z]],
                            tick[z],
                            u[z],
                            v[z],
                            round(prob[z], 3),
                            p["y"][z],
                            f["state"][i[z]],
                            f["a"][i[z]],
                            f["v"][i[z]],
                            f["dt"][i[z]],
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentcoach.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
