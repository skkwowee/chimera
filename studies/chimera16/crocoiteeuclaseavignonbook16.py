"""Replay warnings under a specificity threshold, restricting to early enough tactical contexts."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, path, read
from crocoiteeuclaseavignonfield16 import cache, pop, weave
from crocoiteeuclasewanelaw16 import OUT


def predictors(k, z, s):
    base = 1 - z[k + "diagonal"][:, 0]
    yield "arles", base
    for tag in ["cue", "none", "swap", "single"]:
        yield tag, (base + s[k + tag + "100"][: len(base), 0]) / 2


def main():
    b, d, src, n, f = data()
    z = read("bridge", path)
    net = read("seed", cache)
    a = read("data", weave)
    field = read("field", pop)
    r = n["r"]
    tick = n["tick"]
    dt = a["dt"][: len(r)]
    clear = np.bincount(a["i"], field["clear"])[: len(r)] > 0
    wall = np.bincount(a["i"], a["wall0"][a["i"], a["u"], a["v"]])[: len(r)] > 0
    multi = f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1
    rows = []
    for k, _, _ in folds(b, src):
        for tag, p in predictors(k, z, net):
            for label, mask in [("all", multi), ("blocked", multi & ~wall), ("obscured", multi & ~clear)]:
                for cut in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
                    take = np.flatnonzero(mask & (p >= cut))
                    order = take[np.lexsort((tick[take], r[take]))]
                    ids = order[np.unique(r[order], return_index=True)[1]]
                    if len(ids) < 10:
                        continue
                    ok = ids[dt[ids] <= 128]
                    ser, g = np.unique(d.series.to_numpy()[r[ids]], return_inverse=True)
                    w = np.random.default_rng(44).multinomial(len(ser), np.ones(len(ser)) / len(ser), size=2500)
                    lo, hi = np.quantile(w @ np.bincount(g, dt[ids] <= 128) / (w @ np.bincount(g)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            tag=tag,
                            scope=label,
                            cut=cut,
                            calls=len(ids),
                            correct=len(ok),
                            false=len(ids) - len(ok),
                            expected=p[ids].mean(),
                            observed=len(ok) / len(ids),
                            lo=lo,
                            hi=hi,
                            median=np.median(dt[ok]) / 64 if len(ok) else np.nan,
                            second=sum(dt[ok] >= 64),
                        )
                    )
                    if k == "strict_" and label == "blocked" and tag == "cue" and cut == 0.5:
                        for group in [ok, ids[dt[ids] > 128]]:
                            for h in group[np.argsort(-p[group])[:3]]:
                                print(r[h], tick[h], p[h], dt[h], a["actor"][h], a["victim"][h], a["reply"][h])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseavignonbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
