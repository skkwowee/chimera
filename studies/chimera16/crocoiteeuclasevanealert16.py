"""First marks with downstream geometry and damage checks."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    s = read("leave", store)
    z = read("verify", store)
    chain = read("chain", store)
    line = read("line", store)
    ix = line["ix"]
    i = s["i"]
    for k, _, _ in folds(b, src):
        probs = chain[k + "fulllaw"]
        for task, sel, prob, delay, cuts in [
            ("fresh", np.arange(len(i)), probs[:, 2], np.where(s["fresh"], s["leave"], 9999), [0.05, 0.1, 0.15]),
            ("gap", np.arange(len(i)), probs[:, 0], np.where(s["gap"], s["leave"], 9999), [0.3, 0.4, 0.5]),
            ("own", ix, line[k + "realown"], line["own"][ix], [0.2, 0.4, 0.6]),
            ("both", ix, line[k + "realboth"], line["both"][ix], [0.05, 0.1, 0.2]),
        ]:
            hit = delay <= 64
            follow = np.zeros(len(i), bool)
            if task in ("fresh", "gap"):
                follow[z["at"]] = z["named"] if task == "fresh" else z["hurt"] <= 128
            else:
                follow = (s["defender"] <= 128) & (s["defender"] >= line[task])
            rr = r[i[sel]]
            tick = n["tick"][i[sel]]
            for cut in cuts:
                ok = np.flatnonzero(prob >= cut)
                if not len(ok):
                    continue
                ok = ok[np.lexsort((ok, -prob[ok], tick[ok], rr[ok]))]
                picks = ok[np.unique(rr[ok], return_index=True)[1]]
                yes = picks[hit[picks]]
                lead = delay[yes] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=task,
                        cut=cut,
                        eligible=len(np.unique(rr)),
                        calls=len(picks),
                        hits=len(yes),
                        false=len(picks) - len(yes),
                        forecast=prob[picks].mean(),
                        actual=hit[picks].mean(),
                        median=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        verified=follow[sel[yes]].sum(),
                    )
                )
                if k == "strict_" and cut == cuts[1]:
                    for group in [yes[follow[sel[yes]]], yes, picks[~hit[picks]]]:
                        for u in group[:2]:
                            print(
                                task,
                                rr[u],
                                tick[u],
                                s["j"][sel[u]],
                                s["h"][sel[u]],
                                round(prob[u], 3),
                                delay[u],
                                follow[sel[u]],
                                s["defender"][sel[u]],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevanealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
