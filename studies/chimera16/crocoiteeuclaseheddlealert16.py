"""First warning per round for loss of the CT with the largest travel margin."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseheddle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("focus", store)
    g = read("grid", store)
    r = n["r"]
    i = np.arange(len(r))
    j = g["j"][i]
    tick = n["tick"]
    delay = g["delay"][i, j]
    target = delay <= 128
    for k, _, _ in folds(b, src):
        for tag in ["base", "duel", "assist", "pressure"]:
            prob = q[k + tag + "death"]
            for cut in [0.1, 0.2, 0.3, 0.4, 0.5]:
                passed = np.flatnonzero(prob >= cut)
                order = passed[np.lexsort((tick[passed], r[passed]))]
                first = order[np.unique(r[order], return_index=True)[1]]
                yes = first[target[first]]
                lead = delay[yes] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=tag,
                        cut=cut,
                        eligible=len(np.unique(r)),
                        possible=len(np.unique(r[target])),
                        calls=len(first),
                        hits=len(yes),
                        false=len(first) - len(yes),
                        predicted=prob[first].mean() if len(first) else None,
                        observed=len(yes) / max(len(first), 1),
                        median=np.median(lead) if len(lead) else None,
                        half=(lead >= 0.5).sum(),
                    )
                )
                if k == "strict_" and cut == 0.3 and tag == "assist":
                    for group in [yes[lead >= 0.5], first[~target[first]]]:
                        for h in group[:5]:
                            print(
                                r[h],
                                tick[h],
                                j[h],
                                round(prob[h], 3),
                                target[h],
                                delay[h],
                                g["off"][h].sum(),
                                round(g["slack"][h, j[h]], 2),
                                b["win"][src[h]],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseheddlealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
