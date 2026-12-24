"""Post-kill replay calls by the top predicted victim, one call per round."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import keel, loom


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    at = read("access", keel)
    z = read("anchor", loom)
    q = read("risk", keel)
    nxt = read("next", keel)
    mix = read("mix", store)
    react = read("react", store)
    u, v = q["row"], q["v"]
    r = at["r"][u]
    tick = at["tick"][u]
    valid = ~q["multiple"][u]
    target = q["target"][u, v]
    for k, _, _ in folds(b, src):
        for name, prob in dict(
            local=q[k + "viewrisk"], mixed=mix[k + "sound25"], view=mix[k + "view25"], recent=react[k + "recent25"]
        ).items():
            for cut in [0.2, 0.3, 0.4, 0.5]:
                passed = np.flatnonzero(valid & (prob >= cut))
                order = passed[np.lexsort((passed, -prob[passed], tick[passed], r[passed]))]
                first = order[np.unique(r[order], return_index=True)[1]]
                yes = first[target[first]]
                lead = nxt["delay"][u[yes]] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=name,
                        cut=cut,
                        eligible=len(np.unique(r[valid])),
                        calls=len(first),
                        hits=len(yes),
                        false=len(first) - len(yes),
                        predicted=prob[first].mean(),
                        observed=len(yes) / len(first),
                        median=np.median(lead),
                        half=(lead >= 0.5).sum(),
                    )
                )
                if k == "strict_" and cut == 0.3 and name == "mixed":
                    for group in [yes[lead >= 0.5], first[~target[first]]]:
                        for a in group[:4]:
                            h = u[a]
                            print(
                                r[a],
                                tick[a],
                                z["j"][h],
                                z["h"][h],
                                v[a],
                                round(prob[a], 3),
                                target[a],
                                nxt["delay"][h],
                                np.flatnonzero(q["target"][h]),
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweftalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
