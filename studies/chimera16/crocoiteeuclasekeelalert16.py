"""First strict spectator threshold per round. Separate clock pressure from the last live CT."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasekeelaccess16 import loom
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    p = read("pair", loom)
    z = read("anchor", loom)
    a = read("access", store)
    q = read("risk", store)
    duel = read("duel", store)
    nxt = read("next", store)
    s = read("clock", store)
    eligible = ~q["multiple"]
    row, v = q["row"], q["v"]
    live = a["live"]
    margin = s["margin"]
    viable = margin >= 0
    only = viable & (viable.sum(1) == 1)[:, None]
    chosen = only[row, v]
    many = (live[:, 5:].sum(1) > 1)[row]
    for k, _, _ in folds(b, src):
        risk = q[k + "viewrisk"]
        prob = duel[k + "aimin"] * duel[k + "aimgiven"]
        for task, ix, slot, mask, pr, y in [
            ("next", row, v, eligible[row], risk, q["target"][row, v]),
            ("only", row, v, eligible[row] & chosen, risk, q["target"][row, v]),
            ("many", row, v, eligible[row] & chosen & many, risk, q["target"][row, v]),
            ("trade", p["u"], p["g"], eligible[p["u"]], prob, nxt["win"]),
        ]:
            r = a["r"][ix]
            tick = a["tick"][ix]
            for cut in [0, 0.15, 0.25, 0.4, 0.55]:
                passed = np.flatnonzero(mask & (pr >= cut))
                if not len(passed):
                    continue
                passed = passed[np.lexsort((passed, -pr[passed], tick[passed], r[passed]))]
                first = passed[np.unique(r[passed], return_index=True)[1]]
                yes = first[y[first]]
                lead = nxt["delay"][ix[yes]] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=task,
                        cut=cut,
                        eligible=len(np.unique(r[mask])),
                        reads=mask.sum(),
                        calls=len(first),
                        hits=len(yes),
                        false=len(first) - len(yes),
                        predicted=pr[first].mean(),
                        observed=len(yes) / len(first),
                        median=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                    )
                )
                if k == "strict_" and cut == 0.25:
                    for group in [yes[lead >= 0.5], first[~y[first]]]:
                        for hit in group[:2]:
                            h = ix[hit]
                            print(
                                task,
                                r[hit],
                                tick[hit],
                                z["j"][h],
                                z["h"][h],
                                slot[hit],
                                round(pr[hit], 3),
                                y[hit],
                                nxt["delay"][h],
                                np.flatnonzero(q["target"][h]),
                                margin[h, 5:].round(1),
                                round(41 - a["age"][h] / 64, 2),
                                s["y"][h],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeelalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
