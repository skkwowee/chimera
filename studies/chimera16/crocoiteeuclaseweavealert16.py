"""First replay calls per round, with time to first kill and answer scored separately."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    h = read("data", store)
    q = read("return", store)
    law = read("law", store)
    r = n["r"]
    tick = n["tick"]
    j = np.arange(len(r))
    m = np.searchsorted(h["i"], len(r))
    i = h["i"][:m]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    who = h["responder"][j]
    print(
        "reads,rounds,unique replies",
        len(r),
        len(np.unique(r)),
        (who >= 0).sum(),
        len(np.unique(np.c_[r, tick + h["dt"][j]][who >= 0], axis=0)),
    )
    for k, _, _ in folds(b, src):
        mass = law[k + "rollingpairmass"].sum(1)
        prob = np.maximum.reduceat(mass, start)
        top = np.minimum.reduceat(np.where(mass == prob[i], np.arange(m), m), start)
        shooter = h["u"][top]
        victim = h["v"][top]
        pair = (h["actor"][j] == shooter) & (h["victim"][j] == victim)
        helper = q[k + "nowall"]
        for tag, p, y, cuts in [
            ("pair", prob, pair, [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]),
            ("reply", helper.sum(1), who >= 0, [0.05, 0.1, 0.15, 0.2, 0.25]),
            ("player", helper.max(1), who == helper.argmax(1), [0.05, 0.1, 0.15, 0.2, 0.25]),
        ]:
            for cut in cuts:
                passed = np.flatnonzero(p >= cut)
                order = passed[np.lexsort((tick[passed], r[passed]))]
                first = order[np.unique(r[order], return_index=True)[1]]
                hit = first[y[first]]
                lead = h["dt"][hit] / 64
                end = lead if tag == "pair" else lead + h["reply"][hit] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        task=tag,
                        cut=cut,
                        eligible=len(np.unique(r)),
                        possible=len(np.unique(r[h["yes"][j] if tag == "pair" else who >= 0])),
                        calls=len(first),
                        hits=len(hit),
                        false=len(first) - len(hit),
                        predicted=p[first].mean() if len(first) else None,
                        observed=len(hit) / max(len(first), 1),
                        median=np.median(lead) if len(hit) else None,
                        half=(lead >= 0.5).sum(),
                        end=np.median(end) if len(hit) else None,
                    )
                )
                if k == "strict_" and (tag, cut) in [("pair", 0.35), ("player", 0.1)]:
                    for sample in [hit[lead >= 0.5], first[~y[first]]]:
                        for a in sample[:5]:
                            print(
                                tag,
                                r[a],
                                tick[a],
                                round(p[a], 3),
                                shooter[a],
                                victim[a],
                                helper[a].argmax(),
                                h["actor"][a],
                                h["victim"][a],
                                who[a],
                                h["dt"][a],
                                h["reply"][a],
                                h["win"][a],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweavealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
