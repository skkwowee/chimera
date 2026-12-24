"""Forecast alignment from current reads and separately attribute a known unique future turn."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrace16 import build, data, read, sat, store, weave
from crocoiteeuclasearlesfit16 import folds
from crocoiteeuclasesateentime16 import OUT


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read("race", store)
    order, reads, h, count, alt = build(a, l)
    hidden = ~read("field", sat)["wall"].any(1)
    allhidden = np.bincount(h, ~hidden[order]) == 0
    i, u, v = a["i"], a["u"], a["v"]
    r = a["r"][i]
    t = a["tick"][i]
    rows = []
    for mode, key, limit in [("fast", "fit", 28), ("late", "long", 60)]:
        y = l["delay"] <= limit
        old = read(key, store)
        valid = (reads < len(src)) & (count > 1) & (np.bincount(h, y[order]) == 1) & allhidden
        for k, _, _ in folds(b, src):

            def report(mask, p, scope, tag, cut, k=k, mode=mode, y=y):
                idx = np.flatnonzero(mask)
                sort = idx[np.lexsort((-p[idx], t[idx], r[idx]))]
                pick = sort[np.unique(r[sort], return_index=True)[1]]
                if len(pick) < 10:
                    return
                ok = pick[y[pick]]
                ser, g = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                w = np.random.default_rng(44).multinomial(len(ser), np.ones(len(ser)) / len(ser), size=2500)
                lo, hi = np.quantile(w @ np.bincount(g, y[pick]) / (w @ np.bincount(g)), [0.025, 0.975])
                rows.append(
                    dict(
                        split=k[:-1],
                        mode=mode,
                        scope=scope,
                        tag=tag,
                        cut=cut,
                        calls=len(pick),
                        correct=len(ok),
                        false=len(pick) - len(ok),
                        expected=p[pick].mean(),
                        observed=len(ok) / len(pick),
                        lo=lo,
                        hi=hi,
                        median=np.median(l["delay"][ok]) / 64 if len(ok) else np.nan,
                    )
                )
                if k == "strict_" and mode == "late" and tag == "both" and cut == 0.25:
                    for group in [ok, pick[~y[pick]]]:
                        for j in group[np.argsort(-p[group])[:2]]:
                            print(r[j], t[j], u[j], v[j], p[j], l["initial"][j], l["delay"][j])

            for tag in ["both", "context", "wrong"]:
                p = np.zeros(len(i))
                p[l["eligible"]] = old[k + tag]
                for cut in [0.1, 0.2, 0.25, 0.3, 0.4, 0.5]:
                    report((i < len(src)) & l["eligible"] & hidden & (p >= cut), p, "forecast", tag, cut)
            for tag in ["axis", "state", "motion", "rotate"]:
                p = np.zeros(len(i))
                p[order] = z[k + mode + tag]
                mask = np.zeros(len(i), bool)
                mask[order] = valid[h]
                report(mask, p, "given", tag, 0.0)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
