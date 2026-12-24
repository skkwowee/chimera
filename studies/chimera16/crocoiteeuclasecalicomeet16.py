"""One unordered engagement per round with both teams multiple, scored at the same time as direction."""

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
    lookup = np.full((len(a["r"]), 10, 10), -1)
    lookup[i, u, v] = np.arange(len(i))
    rev = lookup[i, v, u]
    assert (rev >= 0).all()
    rows = []
    for k, _, _ in folds(b, src):
        options = dict(mixture(k, f, bank))
        for tag in ["victim", "actor", "avg", "log"]:
            q = options[tag]
            for mode, prob in [("directed", q), ("meeting", q + q[rev])]:
                for cut in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
                    idx = np.flatnonzero(core & (prob >= cut))
                    order = idx[np.lexsort((-q[idx], -prob[idx], tick[idx], r[idx]))]
                    pick = order[np.unique(r[order], return_index=True)[1]]
                    if len(pick) < 2:
                        continue
                    hit = pick[(y | y[rev])[pick]]
                    s, grp = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                    w = np.random.default_rng(712).multinomial(len(s), np.ones(len(s)) / len(s), size=3000)
                    lo, hi = np.quantile(
                        w @ np.bincount(grp, (y | y[rev])[pick]) / (w @ np.bincount(grp)), [0.025, 0.975]
                    )
                    rows.append(
                        dict(
                            split=k[:-1],
                            tag=tag,
                            mode=mode,
                            cut=cut,
                            rounds=len(np.unique(r[core])),
                            calls=len(pick),
                            hits=len(hit),
                            false=len(pick) - len(hit),
                            direct=sum(y[hit]),
                            reversed=sum(y[rev[hit]]),
                            observed=len(hit) / len(pick),
                            expected=(q[pick] + q[rev[pick]]).mean(),
                            lo=lo,
                            hi=hi,
                            median=np.median(dt[hit]) / 64 if len(hit) else np.nan,
                            half=sum(dt[hit] > 32),
                            second=sum(dt[hit] >= 64),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicomeet.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
