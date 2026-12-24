"""Choose one predicted ordered pair per round at a common event threshold."""

import numpy as np
import pandas as pd
from crocoiteeuclasearleslink16 import scenarios as options
from crocoiteeuclasearleslink16 import shares
from crocoiteeuclaselyonlink16 import bank, folds
from crocoiteeuclasenimesfit16 import data, read, weave
from crocoiteeuclasesateentime16 import OUT


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    z = shares()
    pack = bank()
    r = n["r"]
    i = a["i"]
    u = a["u"]
    v = a["v"]
    tick = a["tick"][: len(r)]
    hit = (a["actor"][i] == u) & (a["victim"][i] == v)
    dt = a["dt"][i]
    possible = f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1
    rows = []
    for k, _, _ in folds(b, src):
        choices = list(options(a, k, pack, z))
        for scope in ["any", "late"]:
            for cut in [0.2, 0.3, 0.4, 0.5, 0.6]:
                _, q, p, _ = choices[1]
                mass = np.bincount(i, p if scope == "late" else q + p)[: len(r)]
                idx = np.flatnonzero(possible & (mass >= cut))
                order = idx[np.lexsort((tick[idx], r[idx]))]
                reads = order[np.unique(r[order], return_index=True)[1]]
                if len(reads) < 10:
                    continue
                series, g = np.unique(d.series.to_numpy()[r[reads]], return_inverse=True)
                w = np.random.default_rng(21).multinomial(len(series), np.ones(len(series)) / len(series), size=2500)

                def draws(x, w=w, g=g):
                    return (w @ np.bincount(g, x)) / (w @ np.bincount(g))

                for name, q, p, _ in choices[1:]:
                    x = p if scope == "late" else q + p
                    top = np.full(len(a["r"]), -1.0)
                    np.maximum.at(top, i, x)
                    lookup = np.full(len(top), len(i))
                    np.minimum.at(lookup, i, np.where(x == top[i], np.arange(len(i)), len(i)))
                    ids = lookup[reads]
                    ok = hit[ids] & ((dt[ids] > 32) | (scope == "any"))
                    if name == "oxford":
                        base = ok
                        old = ids
                    gain = ok & ~base
                    lost = base & ~ok
                    lo, hi = np.quantile(draws(ok), [0.025, 0.975])
                    low, high = np.quantile(draws(gain.astype(float) - lost), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            scope=scope,
                            cut=cut,
                            tag=name,
                            calls=len(ids),
                            correct=ok.sum(),
                            false=(~ok).sum(),
                            gain=gain.sum(),
                            lost=lost.sum(),
                            expected=x[ids].mean(),
                            observed=ok.mean(),
                            lo=lo,
                            hi=hi,
                            diff_low=low,
                            diff_high=high,
                            median=np.median(dt[ids[ok]]) / 64 if ok.any() else np.nan,
                            second=(dt[ids[ok]] >= 64).sum(),
                        )
                    )
                    if k == "strict_" and name == "diagonal" and cut == 0.4:
                        for group in [gain, lost]:
                            for j in np.flatnonzero(group)[np.argsort(-x[ids[group]])[:2]]:
                                t = reads[j]
                                print(
                                    scope,
                                    r[t],
                                    tick[t],
                                    u[old[j]],
                                    v[old[j]],
                                    u[ids[j]],
                                    v[ids[j]],
                                    x[ids[j]],
                                    a["actor"][t],
                                    a["victim"][t],
                                    a["dt"][t],
                                    a["reply"][t],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlesbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
