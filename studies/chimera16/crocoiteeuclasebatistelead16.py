"""Forecast a first opening 16–48 ticks ahead. Earlier events remain false calls."""

import numpy as np
import pandas as pd
from crocoiteeuclasebatistecalls16 import select
from crocoiteeuclasebatistefit16 import OUT, bob, data, folds, read, store


def main():
    b, d, *_ = data()
    o, t = [read(k, bob) for k in ["data", "task"]]
    g, z, w = [read(k, store) for k in ["fine", "edge", "bins"]]
    m = t["ally"]
    i, j, u = [t[k][m] for k in ["i", "j", "u"]]
    r = o["r"][i]
    keep = o["core"][i] & ~g["same"][:, 0]
    rows = []
    for k, _, _ in folds(b, o["src"]):
        for tag, p in [
            ("bin", w[k + "both"]),
            ("shape", z[k + "shape"]),
            ("both", z[k + "both"]),
            ("old", w[k + "old"]),
            ("wrong", w[k + "wrong"]),
        ]:
            q = p[:, 2]
            y = z["y"][:, 2]
            for cut in [0.1, 0.15, 0.2, 0.25]:
                a = select(o, i, q, keep, cut)
                if not len(a):
                    continue
                hits = a[y[a]]
                s, group = np.unique(d.series.to_numpy()[r[a]], return_inverse=True)
                rng = np.random.default_rng(654)
                weight = rng.multinomial(len(s), np.ones(len(s)) / len(s), size=2500)
                lo, hi = np.quantile(weight @ np.bincount(group, y[a]) / (weight @ np.bincount(group)), [0.025, 0.975])
                early = sum(z["dt"][a] < 16)
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        rounds=len(np.unique(r[keep])),
                        possible=len(np.unique(r[keep & y])),
                        calls=len(a),
                        correct=len(hits),
                        false=len(a) - len(hits),
                        early=early,
                        forecast=q[a].mean(),
                        observed=y[a].mean(),
                        low=lo,
                        high=hi,
                        median=np.median(z["dt"][hits]) / 64 if len(hits) else np.nan,
                        half=sum(z["dt"][hits] >= 32),
                    )
                )
                if k == "strict_" and tag == "bin" and cut == 0.15:
                    for group in [hits, a[~y[a]]]:
                        for v in group[np.argsort(-q[group])[:3]]:
                            print(
                                "r tick j u p dt trade death",
                                r[v],
                                o["tick"][i[v]],
                                j[v],
                                u[v],
                                q[v],
                                z["dt"][v],
                                t["reply"][m][v],
                                t["death"][m][v],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebatistelead.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
