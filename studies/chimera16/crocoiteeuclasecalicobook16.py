"""Replay one directed duel call per round. Never used for player-facing advice."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoblend16 import OUT, data, folds, grid, mixture, pop, read, weave


def main():
    b, d, src, n, _ = data()
    a = read("data", weave)
    f = read("field", pop)
    bank = grid()
    i, u, v = a["i"], a["u"], a["v"]
    r = a["r"][i]
    tick = a["tick"][i]
    multi = f["space"][f["sender"], 1:3].min(1) > 1
    core = (i < len(src)) & multi
    y = (a["actor"][i] == u) & (a["victim"][i] == v)
    dt = a["dt"][i]
    rows = []
    for k, _, _ in folds(b, src):
        options = dict(mixture(k, f, bank))
        for tag in ["victim", "actor", "avg", "log"]:
            q = options[tag]
            for cut in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
                idx = np.flatnonzero(core & (q >= cut))
                order = idx[np.lexsort((-q[idx], tick[idx], r[idx]))]
                pick = order[np.unique(r[order], return_index=True)[1]]
                if len(pick) < 2:
                    continue
                hit = pick[y[pick]]
                s, grp = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                w = np.random.default_rng(712).multinomial(len(s), np.ones(len(s)) / len(s), size=3000)
                lo, hi = np.quantile(w @ np.bincount(grp, y[pick]) / (w @ np.bincount(grp)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        rounds=len(np.unique(r[core])),
                        possible=len(np.unique(r[core & y])),
                        calls=len(pick),
                        hits=len(hit),
                        false=len(pick) - len(hit),
                        noevent=sum(~a["yes"][i[pick]]),
                        trades=sum(a["reply"][i[hit]] <= 128),
                        observed=y[pick].mean(),
                        expected=q[pick].mean(),
                        lo=lo,
                        hi=hi,
                        median=np.median(dt[hit]) / 64 if len(hit) else np.nan,
                        half=sum(dt[hit] > 32),
                        second=sum(dt[hit] >= 64),
                    )
                )
                if tag == "avg" and cut == 0.3 and k == "strict_":
                    for group in [hit[dt[hit] >= 64], hit[a["reply"][i[hit]] <= 128], pick[~y[pick]]]:
                        for j in group[np.argsort(-q[group])[:2]]:
                            h = i[j]
                            print(
                                r[j],
                                tick[j],
                                u[j],
                                v[j],
                                q[j],
                                a["actor"][h],
                                a["victim"][h],
                                dt[j],
                                a["reply"][h],
                                a["responder"][h],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicobook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
