"""One spectator replay call per round at the first qualifying death landmark."""

import numpy as np
import pandas as pd
from crocoiteeuclasebatistefit16 import OUT, bob, data, folds, read, store


def select(o, i, q, keep, thresh):
    where = np.flatnonzero(keep & (q >= thresh))
    order = where[np.lexsort((-q[where], o["tick"][i[where]], o["r"][i[where]]))]
    return order[np.unique(o["r"][i[order]], return_index=True)[1]]


def main():
    b, d, *_ = data()
    o, t = [read(k, bob) for k in ["data", "task"]]
    g, p, z = [read(k, store) for k in ["ray", "fine", "edge"]]
    m = t["ally"]
    i, j, u = [t[k][m] for k in ["i", "j", "u"]]
    r = o["r"][i]
    keep = o["core"][i] & ~g["now"][:, 0]
    y = z["dt"] <= 32
    trade = t["reply"][m] <= 96
    fail = t["death"][m] <= 96
    rows = []
    bins = read("bins", store)
    flips = np.flatnonzero(keep & y)
    h = z["dt"][flips] - 1
    print(
        "core,blocked,open,flips",
        sum(o["core"][i]),
        sum(keep),
        sum(~g["now"][:, 0] & o["core"][i] & (z["dt"] <= 64)),
        len(flips),
    )
    print("neither,personal,source,both", np.bincount(p["fixed"][flips, h].astype(int) + 2 * p["react"][flips, h]))
    print("trades and deaths among flips", sum(trade[flips]), sum(fail[flips]))
    for k, _, _ in folds(b, o["src"]):
        for tag in ["both", "old", "wrong", "personal", "shooter"]:
            q = bins[k + tag][:, 0]
            for cut in [0.10, 0.20, 0.30, 0.50]:
                a = select(o, i, q, keep, cut)
                if not len(a):
                    continue
                hits = a[y[a]]
                dt = z["dt"][hits] / 64
                s, group = np.unique(d.series.to_numpy()[r[a]], return_inverse=True)
                rng = np.random.default_rng(198)
                w = rng.multinomial(len(s), np.ones(len(s)) / len(s), size=2500)
                lo, hi = np.quantile(w @ np.bincount(group, y[a]) / (w @ np.bincount(group)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        rounds=len(np.unique(r[keep])),
                        possible=len(np.unique(r[flips])),
                        calls=len(a),
                        hits=len(hits),
                        false=len(a) - len(hits),
                        forecast=q[a].mean(),
                        observed=y[a].mean(),
                        lo=lo,
                        hi=hi,
                        sustained=sum(z["sustain"][a] <= 32),
                        median=np.median(dt) if len(dt) else np.nan,
                        quarter=sum(dt >= 0.25),
                        trade=sum(trade[a]),
                        death=sum(fail[a]),
                    )
                )
                if k == "strict_" and tag == "both" and cut == 0.30:
                    for group in [hits, a[~y[a]]]:
                        for v in group[np.argsort(-q[group])[:3]]:
                            print(
                                "round tick j u prob dt sustain trade death",
                                r[v],
                                o["tick"][i[v]],
                                j[v],
                                u[v],
                                q[v],
                                z["dt"][v],
                                z["sustain"][v],
                                t["reply"][m][v],
                                t["death"][m][v],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebatistemark.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
