"""First eligible call within a round. Compare both fixed cutoffs and retrospective equal volumes."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    from crocoiteeuclaseplyoptions16 import inputs

    p, m, f, options = inputs()
    i = p["i"]

    choice = np.bincount(i) > 1
    rows = []

    tick = n["tick"][i]
    for scope, mask in [("all", i >= 0), ("choice", choice[i]), ("blocked", choice[i] & p["blocked"])]:
        ids = np.unique(r[i[mask]])
        series, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
        w = np.random.default_rng(4152).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
        rnd = r[i]
        for k, _, _ in forecasts(b, src):
            for budget in [100, 200, 346, -0.45, -0.50, -0.55, -0.60]:
                by = {}
                stats = {}
                for tag, prob in options(k):
                    if tag not in ["lead", "far", "now", "pairroute", "pairnow", "focus", "feet", "joint", "mix"]:
                        continue
                    if budget < 0 and tag in ["raw", "far", "blocked"]:
                        continue
                    peak = np.zeros(len(d))
                    np.maximum.at(peak, rnd[mask], prob[mask])
                    cut = np.sort(peak[ids])[-budget] if budget > 0 else -budget
                    ix = np.flatnonzero(mask & (prob >= cut))
                    if not len(ix):
                        continue
                    order = ix[np.lexsort((ix, -prob[ix], tick[ix], rnd[ix]))]
                    pick = order[np.unique(rnd[order], return_index=True)[1]]
                    if budget > 0:
                        assert len(pick) == budget
                    yes = p["y"][pick]
                    hit = pick[yes]
                    dt = f["dt"][i[hit]] / 64
                    obs = np.zeros(len(d))
                    obs[rnd[hit]] = 1
                    by[tag] = obs[ids]
                    stats[tag] = dict(
                        scope=scope,
                        split=k[:-1],
                        budget=budget,
                        design=tag,
                        cut=cut,
                        eligible=len(ids),
                        calls=len(pick),
                        hits=len(hit),
                        false=len(pick) - len(hit),
                        late=sum(p["event"][pick]) - len(hit),
                        median=np.median(dt) if len(dt) else None,
                        pred=prob[pick].mean() if tag not in ["raw", "blocked", "far"] else None,
                        observed=yes.mean(),
                    )
                    group0, rev0 = np.unique(d.series.to_numpy()[rnd[pick]], return_inverse=True)
                    weights = np.random.default_rng(3828).multinomial(
                        len(group0), np.ones(len(group0)) / len(group0), size=2500
                    )
                    a, b1 = np.quantile(
                        weights @ np.bincount(rev0, weights=yes) / (weights @ np.bincount(rev0)), [0.025, 0.975]
                    )
                    stats[tag].update(precision_low=a, precision_high=b1)
                    if scope == "choice" and k == "strict_" and tag == "pairroute" and budget == -0.50:
                        for z in pick:
                            print(
                                rnd[z],
                                tick[z],
                                p["u"][z],
                                p["v"][z],
                                round(prob[z], 3),
                                p["event"][z],
                                p["y"][z],
                                f["dt"][i[z]],
                            )
                for tag, row in stats.items():
                    if budget > 0:
                        diff = by["pairroute"] - by[tag]
                        lo, hi = np.quantile(w @ np.bincount(group, weights=diff), [0.025, 0.975])
                        row.update(route_minus_other=diff.sum(), low=lo, high=hi)
                    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplyalerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
