"""Forecast a firearm return before the opening death, with and without an identified helper."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import bank, data, folds, generate, read, weave
from crocoiteeuclaselyonnet16 import path
from crocoiteeuclasesateentime16 import OUT


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    pack = bank()
    z = read("race", path)
    edge = z["edge"]
    i = a["i"][edge]
    j = a["u"][z["idx"]]
    r = n["r"]
    tick = a["tick"][: len(r)]
    dt = a["dt"][: len(r)]
    trade = a["reply"][: len(r)] <= 128
    who = a["responder"][: len(r)]
    rows = []
    for k, _, _ in folds(b, src):
        _, q, p, _ = next(item for item in generate(a, k, pack) if item[0] == "oxford")
        for tag, x in [
            ("calico", pack[1][k + "motion"]),
            ("view", z[k + "view"]),
            ("rotate", z[k + "rotate"]),
            ("shape", z[k + "shape"]),
        ]:
            dist = np.bincount(10 * i + j, (q + p)[edge] * x, minlength=10 * len(a["r"])).reshape(-1, 10)[: len(r)]
            for label, prob, hit in [("any", dist.sum(1), trade), ("slot", dist.max(1), dist.argmax(1) == who)]:
                for cut in [0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3]:
                    ids = np.flatnonzero(prob >= cut)
                    order = ids[np.lexsort((tick[ids], r[ids]))]
                    pick = order[np.unique(r[order], return_index=True)[1]]
                    if len(pick) < 10:
                        continue
                    ok = pick[hit[pick]]
                    ser, g = np.unique(d.series.to_numpy()[r[pick]], return_inverse=True)
                    w = np.random.default_rng(21).multinomial(len(ser), np.ones(len(ser)) / len(ser), size=2500)
                    lo, hi = np.quantile(w @ np.bincount(g, hit[pick]) / (w @ np.bincount(g)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            scope=label,
                            tag=tag,
                            cut=cut,
                            calls=len(pick),
                            correct=len(ok),
                            false=len(pick) - len(ok),
                            expected=prob[pick].mean(),
                            observed=hit[pick].mean(),
                            low=lo,
                            high=hi,
                            median=np.median(dt[ok]) / 64 if len(ok) else np.nan,
                            second=sum(dt[ok] >= 64),
                        )
                    )
                    if tag == "view" and k == "strict_" and label == "slot" and cut == 0.1:
                        for group in [ok, pick[~hit[pick]]]:
                            for h in group[np.argsort(-prob[group])[:2]]:
                                print(
                                    r[h],
                                    tick[h],
                                    prob[h],
                                    dist[h].argmax(),
                                    a["actor"][h],
                                    a["victim"][h],
                                    dt[h],
                                    who[h],
                                    a["reply"][h],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselyonbook.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
