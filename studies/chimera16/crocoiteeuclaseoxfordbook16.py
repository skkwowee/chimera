"""Replay a frozen set of projected-opening calls. Compare winner choices without changing call time."""

import numpy as np
import pandas as pd
from crocoiteeuclaseoxfordlink16 import bundle, forecasts
from crocoiteeuclaseoxfordpool16 import data, folds, pairs, read, store, weave
from crocoiteeuclasesateentime16 import OUT


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    pack = bundle()
    z = read("seed", store)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    r = a["r"][i]
    t = a["tick"][i]
    dt = a["dt"][i]
    eligible = (i < len(src)) & (f["live"].reshape(-1, 2, 5).sum(2).min(1)[i.clip(max=len(src) - 1)] > 1)
    opening = np.isin(np.arange(len(i)), pack[0][0]["ix"])
    actual = yes & (dt > 32)
    rows = []
    for k, _, _ in folds(b, src):
        _, q = forecasts(a, k, pack)
        mass = q[e] + q[rev]
        orig = q[e] / mass
        for scope, m in [("open", eligible & opening), ("all", eligible)]:
            for cut in [0.12, 0.2, 0.3, 0.4]:
                idx = np.flatnonzero(m & (mass >= cut))
                order = idx[np.lexsort((-mass[idx], t[idx], r[idx]))]
                pick = order[np.unique(r[order], return_index=True)[1]]
                for tag in ["tartan", "joint", "core", "sound", "swap", "state", "wrong", "lag"]:
                    pred = orig if tag == "tartan" else (orig + z[k + tag]) / 2
                    conf = np.maximum(pred, 1 - pred)
                    for threshold in [0.5, 0.7, 0.8]:
                        ids = pick[conf[pick] >= threshold]
                        if len(ids) < 10:
                            continue
                        hit = ids[actual[ids]]
                        ok = hit[(pred[hit] > 0.5) == y[hit]]
                        switched = (orig[hit] > 0.5) != (pred[hit] > 0.5)
                        gain = ((pred[hit] > 0.5) == y[hit]) & switched
                        ser, g = np.unique(d.series.to_numpy()[r[ids]], return_inverse=True)
                        w = np.random.default_rng(21).multinomial(len(ser), np.ones(len(ser)) / len(ser), size=2500)
                        correct = actual[ids] & ((pred[ids] > 0.5) == y[ids])
                        lo, hi = np.quantile(w @ np.bincount(g, correct) / (w @ np.bincount(g)), [0.025, 0.975])
                        rows.append(
                            dict(
                                split=k[:-1],
                                scope=scope,
                                cut=cut,
                                tag=tag,
                                confidence=threshold,
                                calls=len(ids),
                                pair=len(hit),
                                correct=len(ok),
                                false=len(ids) - len(ok),
                                gain=gain.sum(),
                                lost=switched.sum() - gain.sum(),
                                expected=(mass[ids] * conf[ids]).mean(),
                                observed=correct.mean(),
                                lo=lo,
                                hi=hi,
                                median=np.median(dt[ok]) / 64 if len(ok) else np.nan,
                                second=sum(dt[ok] >= 64),
                            )
                        )
                        if tag == "joint" and k == "strict_" and cut == 0.2 and scope == "open" and threshold == 0.5:
                            for mask in [gain, switched & ~gain]:
                                group = hit[mask]
                                for j in group[np.argsort(-conf[group])[:3]]:
                                    h = i[j]
                                    print(
                                        r[j],
                                        t[j],
                                        a["u"][e[j]],
                                        a["v"][e[j]],
                                        mass[j],
                                        orig[j],
                                        pred[j],
                                        a["actor"][h],
                                        a["victim"][h],
                                        dt[j],
                                        a["reply"][h],
                                        a["responder"][h],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseoxfordbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
