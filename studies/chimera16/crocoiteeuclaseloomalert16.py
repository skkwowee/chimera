"""First model crossing per round. Treat every player prediction as a spectator bookmark."""

import numpy as np
import pandas as pd
from crocoiteeuclasecanthistory16 import store as cant
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclaseloomorder16 import predictions
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    p = read("pair", store)
    z = read("anchor", store)
    q = read("model", store)
    team = read("value", store)
    branch = read("branch", store)
    label = read("label", store)
    short = read("team", cant)
    old = read("team", flint)
    for k, _, _ in folds(b, src):
        double, link = next((a, b) for name, a, b in predictions(k, branch, short, old) if name == "fasteight")
        for name, prob, rr, tick, delay, limit, cuts in [
            ("trade", q[k + "aimtrade"], p["r"], p["tick"], p["trade"], 128, [0.2, 0.35, 0.5]),
            ("hurt", q[k + "aimdamage"], p["r"], p["tick"], p["hurt"], 64, [0.2, 0.35, 0.5]),
            (
                "team",
                team[k + "aimtrade"],
                r[z["i"]],
                n["tick"][z["i"]] + z["dt"],
                np.where(p["kill"] < p["repeat"], p["kill"], 9999),
                128,
                [0.2, 0.35, 0.5],
            ),
            ("linked", link, r, n["tick"], np.where(label["linked"], label["step"], 9999), 128, [0.05, 0.1, 0.2]),
            ("both", double, r, n["tick"], np.where(label["both"], label["step"], 9999), 128, [0.05, 0.1, 0.2]),
        ]:
            for cut in cuts:
                passed = np.flatnonzero(prob >= cut)
                if not len(passed):
                    continue
                passed = passed[np.lexsort((passed, -prob[passed], tick[passed], rr[passed]))]
                first = passed[np.unique(rr[passed], return_index=True)[1]]
                yes = first[delay[first] <= limit]
                lead = delay[yes] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=name,
                        cut=cut,
                        eligible=len(np.unique(rr)),
                        calls=len(first),
                        hits=len(yes),
                        false=len(first) - len(yes),
                        predicted=prob[first].mean(),
                        observed=len(yes) / len(first),
                        median=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                    )
                )
                if k == "strict_" and cut == 0.35 and name == "trade":
                    for group in [yes[lead >= 0.5], yes, first[delay[first] > limit]]:
                        for a in group[:3]:
                            print(
                                rr[a],
                                tick[a],
                                p["j"][a],
                                p["h"][a],
                                p["g"][a],
                                round(prob[a], 3),
                                delay[a],
                                p["hurt"][a],
                                p["loss"][a],
                                round(p["spacing"][a]),
                                p["clear"][a],
                                p["aim"][a, :2].round(1),
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
