"""First directional approach, slow fire, and post-impact reply marks per round."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasecant" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()

    rows = []

    s = read("pose", flint)
    q = read("model", store)
    e = read("events", flint)
    gates = read("gates", store)
    z = read("late", store)
    a = read("land", store)
    rep = read("reply", flint)
    sel = a["sel"]
    u = rep["u"][sel]
    for k, _, _ in folds(b, src):
        for name, prob, delay, limit, cuts in [
            ("early", q[k + "oneearly"], e["exposure"], 16, [0.25, 0.4, 0.6]),
            ("open", q[k + "oneopen"], e["exposure"], 64, [0.3, 0.5, 0.7]),
            ("slow", gates[k + "kinstop"], np.where(gates["stop"], e["fire"], 9999), 32, [0.1, 0.2, 0.3]),
            ("reply", z[k + "viewreply"], np.where(z["returned"], rep["reverse"][sel] - 8, 9999), 56, [0.2, 0.35, 0.5]),
        ]:
            late = name == "reply"
            subset = u if late else np.arange(len(prob))
            rr = s["r"][subset]
            tick = s["tick"][subset] + (a["dt"] if late else 0)
            eligible = gates["active"] if name == "slow" else rr >= 0
            for cut in cuts:
                passed = np.flatnonzero(eligible & (prob >= cut))
                if not len(passed):
                    continue
                passed = passed[np.lexsort((passed, -prob[passed], tick[passed], rr[passed]))]
                first = passed[np.unique(rr[passed], return_index=True)[1]]
                yes = first[delay[first] <= limit]
                lead = delay[yes] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=name,
                        cut=cut,
                        eligible=len(np.unique(rr[eligible])),
                        calls=len(first),
                        hits=len(yes),
                        false=len(first) - len(yes),
                        predicted=prob[first].mean(),
                        observed=len(yes) / len(first),
                        median=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                    )
                )
                if k == "strict_" and cut == cuts[1]:
                    for group in [yes[lead >= 0.5], yes, first[delay[first] > limit]]:
                        for p in group[:2]:
                            v = subset[p]
                            print(
                                name,
                                rr[p],
                                tick[p],
                                s["j"][v],
                                s["h"][v],
                                round(prob[p], 3),
                                delay[p],
                                e["exposure"][v],
                                e["fire"][v],
                                e["hit"][v],
                                e["reply"][v],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecantalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
