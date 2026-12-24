"""Score the first named returner. A correct name with insufficient lead is a failed call."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasespool" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    f = read("field", store)
    p = read("lead", store)
    risk = read("trade", store)
    i, j = f["i"], f["j"]
    keep = o["core"][i] & (o["lag"][i] <= 32)
    r = o["r"][i]
    tick = o["tick"][i]
    delta = o["reply"][i] - o["lag"][i]
    for k, _, _ in folds(b, o["src"]):
        for lead in [16, 32]:
            yes = f["reply"] & (delta >= lead)
            for tag in ["now", "old", "damage", "change", "cues", "raw"]:
                prob = risk[k + "nowreply"] if tag == "raw" else p[k + tag + str(lead)]
                for cut in [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25]:
                    ids = np.flatnonzero(keep & (prob >= cut))
                    order = ids[np.lexsort((j[ids], -prob[ids], tick[ids], r[ids]))]
                    calls = order[np.unique(r[order], return_index=True)[1]]
                    correct = calls[yes[calls]]
                    timing = delta[correct] / 64
                    rows.append(
                        dict(
                            split=k[:-1],
                            lead=lead,
                            design=tag,
                            cut=cut,
                            eligible=len(np.unique(r[keep])),
                            possible=len(np.unique(r[keep & yes])),
                            calls=len(calls),
                            hits=len(correct),
                            false=len(calls) - len(correct),
                            late=sum(f["reply"][calls] & ~yes[calls]),
                            predicted=prob[calls].mean() if len(calls) and tag != "raw" else None,
                            observed=len(correct) / max(1, len(calls)),
                            median=np.median(timing) if len(timing) else None,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespooluse.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
