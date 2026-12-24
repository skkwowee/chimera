"""Unique-hit bookmarks and distinct same-shooter returns."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()

    rows = []

    e = read("events", store)
    q = read("reply", store)
    m = read("race", store)
    s = read("pose", store)
    u = q["u"]
    r = s["r"][u]
    tick = s["tick"][u] + e["hit"][u]
    trade = (e["kill"][u] <= e["hit"][u] + 128) & (e["actor"][u] > e["kill"][u]) & (e["actor"][u] <= e["kill"][u] + 128)
    with np.load(OUT / "popfire-local.npz") as z:
        rr, time, g, v, gun, kind, _ = z["events"].T
    valid = (kind == 1) & (gun == 1) & (g >= 0) & (v >= 0) & (g // 5 != v // 5)
    keys = np.unique((rr[valid].astype(np.int64) * 10 + v[valid]) * 10**7 + time[valid])
    deaths = (r.astype(np.int64) * 10 + s["j"][u]) * 10**7 + s["tick"][u] + e["actor"][u]
    trade &= np.isin(deaths, keys)
    print("trades", trade.sum(), len(np.unique(deaths[trade])))
    for k, _, _ in folds(b, src):
        prob = m[k + "viewlaw"][:, 1]
        for cut in [0.35, 0.5, 0.65]:
            sel = np.flatnonzero(prob >= cut)
            order = sel[np.lexsort((sel, -prob[sel], tick[sel], r[sel]))]
            pick = order[np.unique(r[order], return_index=True)[1]]
            yes = pick[q["returned"][pick]]
            lead = q["reverse"][yes] / 64
            rows.append(
                dict(
                    split=k[:-1],
                    threshold=cut,
                    eligible=len(np.unique(r)),
                    calls=len(pick),
                    hits=len(yes),
                    false=len(pick) - len(yes),
                    forecast=prob[pick].mean(),
                    actual=len(yes) / len(pick),
                    median=np.median(lead) if len(lead) else np.nan,
                    half=(lead >= 0.5).sum(),
                )
            )
            if k == "strict_" and cut == 0.5:
                for ids in [yes[lead >= 0.5], pick[~q["returned"][pick]]]:
                    for t in ids[:2]:
                        print(
                            r[t], tick[t], s["j"][u[t]], s["h"][u[t]], round(prob[t], 3), q["reverse"][t], q["dead"][t]
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintcounter.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
