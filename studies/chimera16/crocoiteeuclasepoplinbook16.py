"""First named delayed-damage bookmark per round, including early and wrong-slot misses."""

import numpy as np
import pandas as pd
from crocoiteeuclasepoplinfit16 import data, folds, read, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, f, *_ = data()
    z = read("fit", store)
    a = read("field", store)
    m = a["h"] < len(src)
    h, j = a["h"][m], a["j"][m]
    r = n["r"][h]
    tick = n["tick"][h]
    y = a["y"][m, 1]
    sent = a["sent"][m]
    dt = np.full(len(src), 9999)
    np.minimum.at(dt, h, sent)
    live = f["live"]
    amount = live.reshape(-1, 2, 5).sum(2)[h, j // 5]
    rows = []
    for k, _, _ in folds(b, src):
        for name in ["move", "now", "old", "swap", "linedrift", "linewrong"]:
            prob = z[k + name][m, 0]
            for scope, eligible in [("all", m[m]), ("multiple", amount > 1)]:
                for cut in [0.08, 0.12, 0.16, 0.2, 0.25]:
                    idx = np.flatnonzero(eligible & (prob >= cut))
                    order = idx[np.lexsort((-prob[idx], tick[idx], r[idx]))]
                    pick = order[np.unique(r[order], return_index=True)[1]]
                    if not len(pick):
                        continue
                    hit = pick[y[pick]]
                    s, grp = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                    rng = np.random.default_rng(409)
                    w = rng.multinomial(len(s), np.ones(len(s)) / len(s), size=2500)
                    lo, hi = np.quantile(w @ np.bincount(grp, y[pick]) / (w @ np.bincount(grp)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            tag=name,
                            scope=scope,
                            cut=cut,
                            rounds=len(np.unique(r[eligible])),
                            possible=len(np.unique(r[y & eligible])),
                            calls=len(pick),
                            hits=len(hit),
                            false=len(pick) - len(hit),
                            early=sum(dt[h[pick]] <= 32),
                            absent=sum(dt[h[pick]] > 128),
                            observed=y[pick].mean(),
                            expected=prob[pick].mean(),
                            lo=lo,
                            hi=hi,
                            median=np.median(sent[hit]) / 64 if len(hit) else np.nan,
                            second=sum(sent[hit] >= 64),
                        )
                    )
                    if k == "strict_" and name == "linedrift" and cut == 0.16 and scope == "multiple":
                        for group in [hit, pick[~y[pick]]]:
                            for i in group[np.argsort(-prob[group])[:3]]:
                                print(r[i], tick[i], j[i], prob[i], sent[i], dt[h[i]], a["death"][m][i])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepoplinbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
