"""One spectator bookmark per round, timed from the actual decision instant."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasespooldata16 import LAGS
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    f = read("field", store)
    p = read("trade", store)
    i, j = f["i"], f["j"]
    r = o["r"][i]
    lag = o["lag"][i]
    tick = o["tick"][i]
    y = f["reply"]
    for k, _, _ in folds(b, o["src"]):
        for tag in ["now", "old", "damage", "state"]:
            prob = p[k + tag + "reply"]
            for stop in LAGS:
                for mode, mask in [("once", lag == stop), ("repeat", lag <= stop)]:
                    eligible = mask & o["core"][i]
                    for cut in [0.1, 0.2, 0.3, 0.4, 0.5]:
                        a = np.flatnonzero(eligible & (prob >= cut))
                        order = a[np.lexsort((j[a], -prob[a], tick[a], r[a]))]
                        first = order[np.unique(r[order], return_index=True)[1]]
                        correct = first[y[first]]
                        lead = (o["reply"][i[correct]] - lag[correct]) / 64
                        rows.append(
                            dict(
                                split=k[:-1],
                                design=tag,
                                stop=stop,
                                mode=mode,
                                cut=cut,
                                eligible=len(np.unique(r[eligible])),
                                possible=len(np.unique(r[eligible & y])),
                                calls=len(first),
                                hits=len(correct),
                                false=len(first) - len(correct),
                                predicted=prob[first].mean() if len(first) else None,
                                observed=len(correct) / max(len(first), 1),
                                median=np.median(lead) if len(lead) else None,
                                half=(lead >= 0.5).sum(),
                                quarter=(lead >= 0.25).sum(),
                            )
                        )
                        if k == "strict_" and tag == "now" and cut == 0.2 and stop == 32 and mode == "repeat":
                            for part in [correct[lead >= 0.5], first[~y[first]], correct[lag[correct] > 0]]:
                                for h in part[:4]:
                                    z = i[h]
                                    print(
                                        r[h],
                                        tick[h],
                                        lag[h],
                                        o["u"][z],
                                        o["v"][z],
                                        j[h],
                                        round(prob[h], 3),
                                        o["who"][z],
                                        o["reply"][z],
                                        f["delay"][h],
                                        o["win"][z],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespoolcalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
