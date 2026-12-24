"""Spectator clips. A projected round update is not a damage probability."""

import numpy as np
import pandas as pd
from crocoiteeuclasechallisbase16 import data, folds, read, store, weave
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, *_ = data()
    a = read("data", weave)
    p = read("pressure", store)
    ref = read("shift", store)
    z = read("label", store)
    size = len(src)
    tick = a["tick"][:size]
    r = n["r"]
    y = a["win"][:size]
    dt = read("exchange", store)["delay"][:size]
    first = dt.min(1)
    kill = z["delay"][:size]
    victim = z["victim"][:size]
    rows = []
    for k, _, _ in folds(b, src):
        base = ref[k + "direct"][:size, 0]
        for tag in ["simple25", "now25", "swap25", "old25", "actual25"]:
            q = p[k + tag]
            shift = q - base
            t = shift > 0
            hit = (first <= 64) & np.where(t, dt[:, 0] < dt[:, 1], dt[:, 1] < dt[:, 0])
            frag = (victim >= 0) & ((victim >= 5) == t)
            for cut in [0.02, 0.04, 0.06, 0.08]:
                ids = np.flatnonzero(abs(shift) >= cut)
                order = ids[np.lexsort((tick[ids], r[ids]))]
                pick = order[np.unique(r[order], return_index=True)[1]]
                if not len(pick):
                    continue
                s, group = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                rng = np.random.default_rng(678)
                w = rng.multinomial(len(s), np.ones(len(s)) / len(s), size=2500)
                lo, hi = np.quantile(w @ np.bincount(group, hit[pick]) / (w @ np.bincount(group)), [0.025, 0.975])
                lead = first[pick[hit[pick]]] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        tag=tag,
                        cut=cut,
                        eligible=len(np.unique(r)),
                        calls=len(pick),
                        correct=sum(hit[pick]),
                        false=sum(~hit[pick]),
                        lo=lo,
                        hi=hi,
                        median=np.median(lead) if len(lead) else np.nan,
                        quarter=sum(lead >= 0.25),
                        kills=sum(frag[pick]),
                        predicted_win=np.where(t, q, 1 - q)[pick].mean(),
                        actual_win=(t == y)[pick].mean(),
                        base=((base - y)[pick] ** 2).mean(),
                        adjusted=((q - y)[pick] ** 2).mean(),
                    )
                )
                if k == "strict_" and tag == "now25" and cut == 0.04:
                    for group in [pick[hit[pick] & frag[pick]], pick[~hit[pick]]]:
                        for v in group[np.argsort(-abs(shift[group]))[:3]]:
                            print(r[v], tick[v], base[v], q[v], dt[v], kill[v], victim[v], y[v])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallisbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
