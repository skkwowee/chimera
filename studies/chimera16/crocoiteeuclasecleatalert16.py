"""First strict spectator bookmarks per round with median lead and downstream harm."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, read, relay, store


def masks(n, count):
    age = n["age"]
    return dict(
        all=age > 0,
        first=age == 32,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        early=age <= 320,
        mid=(age > 320) & (age <= 960),
        late=age > 960,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]

    rows = []

    s = read("response", store)
    p = read("pair", relay)
    ix = s["ix"]
    i = p["i"][ix]
    shot = p["fire"][ix]
    step = p["step"][ix] & ~shot
    for k, _, _ in folds(b, src):
        prob = s[k + "realturn"]
        lift = prob - s[k + "baseturn"]
        for name, eligible in dict(step=step, shot=shot, large=(step | shot) & (lift >= 0.1)).items():
            for cut in [0.35, 0.45, 0.55]:
                sel = np.flatnonzero(eligible & (prob >= cut))
                if not len(sel):
                    continue
                sel = sel[np.lexsort((sel, -prob[sel], n["tick"][i[sel]], r[i[sel]]))]
                pick = sel[np.unique(r[i[sel]], return_index=True)[1]]
                chosen = ix[pick]
                yes = p["turn"][chosen] <= 64
                lead = p["turn"][chosen[yes]] / 64
                damage = p["hit"][chosen]
                after = (damage > p["turn"][chosen]) & (damage <= 128) & yes
                rows.append(
                    dict(
                        split=k[:-1],
                        scope=name,
                        threshold=cut,
                        eligible=len(np.unique(r[i[eligible]])),
                        calls=len(chosen),
                        hits=yes.sum(),
                        false=(~yes).sum(),
                        avg=prob[pick].mean(),
                        actual=yes.mean(),
                        median=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        thenHit=after.sum(),
                    )
                )
                if k == "strict_" and cut == 0.45:
                    for group in [after, ~yes]:
                        for t in np.flatnonzero(group)[:2]:
                            a0 = chosen[t]
                            u = p["i"][a0]
                            print(
                                name,
                                r[u],
                                n["tick"][u],
                                p["j"][a0],
                                p["h"][a0],
                                round(prob[pick[t]], 3),
                                round(lift[pick[t]], 3),
                                p["turn"][a0],
                                damage[t],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
