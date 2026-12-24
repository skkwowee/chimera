"""Compare first exact-pair bookmarks with a delayed target excluding the next half second."""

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
    q = read("race", store)
    law = read("law", store)
    frame = read("frame", store)
    r = n["r"]
    j = np.arange(len(r))
    m = np.searchsorted(h["i"], len(r))
    i = h["i"][:m]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    for k, _, _ in folds(b, src):
        first = q[k + "nowfirst"]
        early = q[k + "nowearly"]
        cond = law[k + "rollingpairmass"] / np.c_[first * early, first * (1 - early)][i]
        for tag in ["round", "frame", "curve", "delay"]:
            key = k + ("curve" if tag == "delay" else tag)
            p = first if tag == "round" else frame[key + "first"]
            e = early if tag == "round" else frame[key + "early"]
            skip = np.minimum(e, frame[key + "soon"]) if tag == "delay" else np.zeros(len(e))
            mass = (cond * np.c_[p * (e - skip), p * (1 - e)][i]).sum(1)
            prob = np.maximum.reduceat(mass, start)
            top = np.minimum.reduceat(np.where(mass == prob[i], np.arange(m), m), start)
            pair = (h["actor"][j] == h["u"][top]) & (h["victim"][j] == h["v"][top])
            target = pair & (h["dt"][j] > (32 if tag == "delay" else 0))
            for cut in [0.1, 0.15, 0.2, 0.25, 0.35, 0.45]:
                ix = np.flatnonzero(prob >= cut)
                order = ix[np.lexsort((n["tick"][ix], r[ix]))]
                calls = order[np.unique(r[order], return_index=True)[1]]
                hit = calls[target[calls]]
                lead = h["dt"][hit] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        design=tag,
                        cut=cut,
                        calls=len(calls),
                        hits=len(hit),
                        false=len(calls) - len(hit),
                        predicted=prob[calls].mean() if len(calls) else None,
                        observed=len(hit) / max(len(calls), 1),
                        median=np.median(lead) if len(hit) else None,
                        half=(lead > 0.5).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweavelead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
