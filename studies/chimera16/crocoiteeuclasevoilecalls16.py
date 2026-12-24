"""First named next-event spectator bookmark per round."""

import numpy as np
import pandas as pd
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    i = g["ix"][g["h"]]
    r = o["r"][i]
    tick = o["tick"][i]
    keep = o["core"][i]
    rows = []
    for k, _, _ in folds(b, o["src"]):
        for tag in ["motion", "now", "old", "swap", "nowhelp"]:
            for j, name in enumerate(["aim", "hit", "kill"]):
                q = z[k + tag][:, j]
                y = z["y"][:, j]
                for cut in [0.1, 0.2, 0.3, 0.4]:
                    candidates = np.flatnonzero(keep & (q >= cut))
                    order = candidates[np.lexsort((-q[candidates], tick[candidates], r[candidates]))]
                    a = order[np.unique(r[order], return_index=True)[1]]
                    if not len(a):
                        continue
                    hits = a[y[a]]
                    dt = g[name][hits] / 64
                    s, group = np.unique(d.series.to_numpy()[r[a]], return_inverse=True)
                    rng = np.random.default_rng(137)
                    w = rng.multinomial(len(s), np.ones(len(s)) / len(s), size=2500)
                    lo, hi = np.quantile(w @ np.bincount(group, y[a]) / (w @ np.bincount(group)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            tag=tag,
                            endpoint=name,
                            cut=cut,
                            rounds=len(np.unique(r[keep])),
                            possible=len(np.unique(r[keep & y])),
                            calls=len(a),
                            correct=len(hits),
                            false=len(a) - len(hits),
                            forecast=q[a].mean(),
                            observed=y[a].mean(),
                            low=lo,
                            high=hi,
                            median=np.median(dt) if len(dt) else np.nan,
                            quarter=sum(dt >= 0.25),
                            half=sum(dt >= 0.5),
                        )
                    )
                    if k == "strict_" and tag == "now" and cut == 0.2:
                        for group in [hits, a[~y[a]]]:
                            for v in group[np.argsort(-q[group])[:2]]:
                                print(
                                    name,
                                    r[v],
                                    tick[v],
                                    g["a"][v],
                                    g["b"][v],
                                    q[v],
                                    y[v],
                                    g["aim"][v],
                                    g["hit"][v],
                                    g["kill"][v],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoilecalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
