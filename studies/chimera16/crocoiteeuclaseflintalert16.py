"""First offline mark per round. Resolve simultaneous candidates by probability."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    m = read("model", store)
    e = read("events", store)
    s = read("pose", store)
    i, j, h = s["i"], s["j"], s["h"]
    rr = r[i]
    tick = s["tick"]
    for k, _, _ in folds(b, src):
        for task, horizon, cuts in [
            ("early", 16, [0.2, 0.4, 0.6]),
            ("open", 64, [0.3, 0.5, 0.7]),
            ("hit", 128, [0.2, 0.35, 0.5]),
        ]:
            delay = e["hit"] if task == "hit" else e["exposure"]
            for tag in ["base", "room", "both"]:
                prob = m[k + tag + task]
                for cut in cuts:
                    sel = np.flatnonzero(prob >= cut)
                    if not len(sel):
                        continue
                    sel = sel[np.lexsort((sel, -prob[sel], tick[sel], rr[sel]))]
                    chosen = sel[np.unique(rr[sel], return_index=True)[1]]
                    yes = chosen[delay[chosen] <= horizon]
                    lead = delay[yes] / 64
                    rows.append(
                        dict(
                            split=k[:-1],
                            model=tag,
                            task=task,
                            threshold=cut,
                            eligible=len(np.unique(rr)),
                            calls=len(chosen),
                            hits=len(yes),
                            false=len(chosen) - len(yes),
                            forecast=prob[chosen].mean(),
                            actual=len(yes) / len(chosen),
                            median=np.median(lead) if len(lead) else np.nan,
                            early=(lead >= 0.5).sum(),
                            damage=((e["hit"][yes] >= delay[yes]) & (e["hit"][yes] <= 128)).sum(),
                        )
                    )
                    if k == "strict_" and tag == "both" and cut == cuts[1]:
                        for group in [yes[lead >= 0.5], yes, chosen[delay[chosen] > horizon]]:
                            for u in group[:2]:
                                print(
                                    task,
                                    rr[u],
                                    tick[u],
                                    j[u],
                                    h[u],
                                    round(prob[u], 3),
                                    round(m[k + "room" + task][u], 3),
                                    e["exposure"][u],
                                    e["hit"][u],
                                    e["kill"][u],
                                    e["reply"][u],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
