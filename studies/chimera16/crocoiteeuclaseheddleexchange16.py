"""Audit whether first warnings precede traded kills, damage or a quiet two seconds."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseheddle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("signal", store)
    g = read("grid", store)
    r = n["r"]
    i = np.arange(len(r))
    j = g["j"][i]
    tick = n["tick"]
    delay = g["delay"][i, j]
    rr, t, killer, v, gun, kind, amount = events()
    index = {}
    for rnd in np.unique(r):
        ix = np.flatnonzero(rr == rnd)
        index[rnd] = ix[np.argsort(t[ix])]
    for k, _, _ in folds(b, src):
        for cut in [0.2, 0.3, 0.4, 0.5]:
            prob = q[k + "duelframe"]
            passed = np.flatnonzero(prob >= cut)
            order = passed[np.lexsort((tick[passed], r[passed]))]
            first = order[np.unique(r[order], return_index=True)[1]]
            outcomes = []
            for h in first:
                ix = index[r[h]]
                after = ix[(t[ix] > tick[h]) & (t[ix] <= tick[h] + 128) & (v[ix] == j[h])]
                kill = after[kind[after] == 1]
                assert (len(kill) > 0) == (delay[h] <= 128)
                if len(kill):
                    m = kill[0]
                    assert t[m] - tick[h] == delay[h]
                    if 0 <= killer[m] < 5 and gun[m] == 1:
                        traded = (
                            (kind[ix] == 1)
                            & (gun[ix] == 1)
                            & (v[ix] == killer[m])
                            & (killer[ix] >= 5)
                            & (killer[ix] < 10)
                            & (killer[ix] != j[h])
                            & (t[ix] > t[m])
                            & (t[ix] <= t[m] + 128)
                        )
                        label = "trade" if traded.any() else "unanswered"
                    else:
                        label = "otherdeath"
                else:
                    hit = (kind[after] == 0) & (amount[after] > 0) & (killer[after] >= 0) & (killer[after] < 5)
                    label = "hurt" if hit.any() else "rest"
                outcomes.append(label)
                if k == "strict_" and cut == 0.3 and outcomes.count(label) <= 2:
                    print(
                        label,
                        r[h],
                        tick[h],
                        j[h],
                        round(prob[h], 3),
                        delay[h],
                        g["off"][h].sum(),
                        round(g["slack"][h, j[h]], 2),
                        b["win"][src[h]],
                    )
            for label in sorted(set(outcomes)):
                idx = first[np.array(outcomes) == label]
                rows.append(
                    dict(
                        split=k[:-1],
                        cut=cut,
                        scope=label,
                        n=len(idx),
                        predicted=prob[idx].mean(),
                        supported=g["off"][idx].any(1).sum(),
                        supportedwins=((1 - b["win"][src[idx]]) * g["off"][idx].any(1)).sum(),
                        ctwins=(1 - b["win"][src[idx]]).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseheddleexchange.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
