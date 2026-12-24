"""Post-kill first calls with observable lead until the next all-cause death."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import keel, loom


def store(k):
    return OUT / ("crocoiteeuclasewarp" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    at = read("access", keel)
    z = read("anchor", loom)
    q = read("risk", keel)
    nxt = read("next", keel)
    contact = read("contact", store)
    m = read("match", store)
    u, v = q["row"], q["v"]
    r = at["r"][u]
    tick = at["tick"][u]
    valid = ~q["multiple"][u]
    target = q["target"][u, v]
    early = nxt["delay"] <= 32
    print("support", early.sum(), early[m["ok"]].sum(), at["prior"].sum(), at["prior"][m["ok"]].sum())
    for k, _, _ in folds(b, src):
        for name, prob in dict(
            local=q[k + "viewrisk"],
            transfer=contact[k + "extracue"],
            blend=(q[k + "viewrisk"] + contact[k + "extracue"]) / 2,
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
                if k == "strict_" and cut == 0.3 and name == "blend":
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
                                z["cues"][h, :, v[a], :2].any(0),
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewarpalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
