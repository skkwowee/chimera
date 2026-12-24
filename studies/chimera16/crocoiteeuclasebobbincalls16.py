"""First qualifying decision per round and task, with delay measured from the +32 read."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasebobbin" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    t = read("task", store)
    q = read("predict", store)
    p = read("pivot", store)
    i, j = t["i"], t["j"]
    live = o["core"][i] & t["ally"]
    ct = live & (j >= 5) & (o["count"][i, 1] >= 2)
    r = o["r"][i]
    tick = o["tick"][i]
    for k, _, _ in folds(b, o["src"]):
        for name, bank, tag, mask, horizon in [
            ("advance", q, "motion", ct, 64),
            ("advance", q, "prior", ct, 64),
            ("advance", q, "wrong", ct, 64),
            ("reply", p, "clear", live, 96),
            ("reply", p, "gaze", live, 96),
            ("reply", p, "damage", live, 96),
        ]:
            prob = bank[k + tag + name]
            yes = t[name] <= horizon
            for cut in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7] if name == "advance" else [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
                ix = np.flatnonzero(mask & (prob >= cut))
                order = ix[np.lexsort((j[ix], -prob[ix], tick[ix], r[ix]))]
                calls = order[np.unique(r[order], return_index=True)[1]]
                hits = calls[yes[calls]]
                lead = t[name][hits] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=name,
                        design=tag,
                        cut=cut,
                        eligible=len(np.unique(r[mask])),
                        possible=len(np.unique(r[mask & yes])),
                        calls=len(calls),
                        hits=len(hits),
                        false=len(calls) - len(hits),
                        predicted=prob[calls].mean() if len(calls) else None,
                        observed=len(hits) / max(1, len(calls)),
                        median=np.median(lead) if len(hits) else None,
                        half=(lead >= 0.5).sum(),
                    )
                )
                if k == "strict_" and (tag, cut) in [("motion", 0.5), ("clear", 0.2)]:
                    for part in [hits[lead >= 0.5], calls[~yes[calls]]]:
                        for x in part[:4]:
                            z = i[x]
                            print(
                                name,
                                r[x],
                                tick[x],
                                o["u"][z],
                                o["v"][z],
                                j[x],
                                round(prob[x], 3),
                                t[name][x],
                                t["sent"][x],
                                t["death"][x],
                                o["tap"][z],
                                o["who"][z],
                                o["win"][z],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbincalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
