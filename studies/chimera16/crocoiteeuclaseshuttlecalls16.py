"""First spectator bookmark for defuse attempts within four seconds, with actor and kit."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    s = read("access", store)
    q = read("gate", store)
    act = read("actor", store)
    r = n["r"]
    tick = n["tick"]
    i = np.arange(len(r))
    who = s["who"][i]
    delay = s["delay"][i]
    yes = delay <= 256
    for k, _, _ in folds(b, src):
        for tag, role in [("route", "route"), ("move", "move"), ("move", "look"), ("wrong", "wrong")]:
            mass = q[k + tag + "soon"][:, None] * act[k + "soon" + role]
            actor = mass.argmax(1) + 5
            prob = mass.max(1)
            for cut in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
                ix = np.flatnonzero(prob >= cut)
                order = ix[np.lexsort((tick[ix], r[ix]))]
                calls = order[np.unique(r[order], return_index=True)[1]]
                hit = calls[yes[calls] & (who[calls] == actor[calls])]
                lead = delay[hit] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        design=role,
                        cut=cut,
                        eligible=len(np.unique(r)),
                        possible=len(np.unique(r[yes])),
                        calls=len(calls),
                        hits=len(hit),
                        wrong_role=yes[calls].sum() - len(hit),
                        false=len(calls) - len(hit),
                        predicted=prob[calls].mean() if len(calls) else None,
                        observed=len(hit) / max(len(calls), 1),
                        median=np.median(lead) if len(hit) else None,
                        one=(lead >= 1).sum(),
                        contact=s["contact"][hit].sum(),
                    )
                )
                if k == "strict_" and role == "look" and cut == 0.15:
                    for sample in [
                        hit[(lead >= 1) & s["contact"][hit]],
                        calls[yes[calls] & (who[calls] != actor[calls])],
                        calls[~yes[calls]],
                    ]:
                        for x in sample[:4]:
                            print(
                                r[x],
                                tick[x],
                                round(prob[x], 3),
                                actor[x],
                                who[x],
                                delay[x],
                                s["contact"][x],
                                a["kit"][x, actor[x]],
                                round(s["dist"][x, actor[x] - 5]),
                                b["win"][src[x]],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttlecalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
