"""Offline replay marks with first-crossing precision and verifiable tick leads."""

import numpy as np
import pandas as pd
from crocoiteeuclasewanelaw16 import OUT, data, folds, read, store


def scopes(count, n):
    return dict(
        all=count[:, 0] > 0,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        lone=count.min(1) == 1,
        late=n["age"] >= 25 * 64,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    risk = read("risk", store)
    forecast = read("forecast", store)
    delay = f["delay"]
    legal = (count > 1).any(1)
    for k, _, _ in folds(b, src):
        p = risk[k + "wound"]
        v = p.argmax(1)
        i = np.arange(len(v))
        danger = delay[i, v]
        # Earliest time either side starting with multiple players loses all of them.
        latest = np.where(f["live"], delay, 0).reshape(-1, 2, 5).max(2)
        collapse = np.where(count >= 2, latest, 9999).min(1)
        wipe = (p + (~f["live"])).reshape(-1, 2, 5).prod(2) * (count >= 2)
        wipes = 1 - (1 - wipe).prod(1)
        for name, prob, lead, h, eligible, cuts in [
            ("death", p[i, v], danger, 128, i >= 0, [0.25, 0.4, 0.55, 0.7]),
            ("wipe", wipes, collapse, 128, legal, [0.01, 0.025, 0.05, 0.1]),
            ("tap", forecast[k + "toward2tap"], a["tap"], 320, i >= 0, [0.2, 0.4, 0.6, 0.8]),
        ]:
            for cut in cuts:
                sel = np.flatnonzero(eligible & (prob >= cut))
                if not len(sel):
                    continue
                sel = sel[np.lexsort((n["tick"][sel], r[sel]))]
                chosen = sel[np.unique(r[sel], return_index=True)[1]]
                hits = chosen[lead[chosen] <= h]
                seconds = lead[hits] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        name=name,
                        cut=cut,
                        eligible=len(np.unique(r[eligible])),
                        alerts=len(chosen),
                        hits=len(hits),
                        false=len(chosen) - len(hits),
                        mean=prob[chosen].mean(),
                        observed=len(hits) / len(chosen),
                        median=np.median(seconds) if len(hits) else np.nan,
                        early=(seconds >= 0.5).sum(),
                    )
                )
                if k == "strict_" and (name, cut) in [("death", 0.4), ("wipe", 0.05), ("tap", 0.4)]:
                    for ids in [hits, chosen[lead[chosen] > h]]:
                        for t in ids[:3]:
                            print(
                                name, r[t], n["tick"][t], round(prob[t], 3), v[t], count[t], lead[t], n["age"][t] / 64
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewanealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
