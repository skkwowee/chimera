"""Offline ranking only. Same count of top scored quiet windows per model."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, weights
from quietrace16 import labels


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"materace-{split}-local.npz")
        r, j = cache["r"], cache["j"]
        y, t = labels(r, j)
        f = d.iloc[r].reset_index(drop=True)
        w = weights(f)
        for limit in (250, 500, 1000):
            chosen = {}
            for key in ("solo", "team", "wrong", "near"):
                score = cache["action_" + key]
                ix = np.lexsort((j, r, -score))[:limit]
                chosen[key] = np.zeros(len(r), bool)
                chosen[key][ix] = True
            for key, mask in chosen.items():
                hits = mask & y["action"]
                delta = (chosen["near"].astype(float) - mask) * y["action"]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        n=limit,
                        unique_rounds=f[hits].groupby(["series", "demo", "round"]).ngroups,
                        hits=hits.sum(),
                        false=limit - hits.sum(),
                        precision=hits.sum() / limit,
                        lead=np.median(t[hits]) / 64,
                        lead32=(t[hits] >= 32).sum(),
                        deal=y["deal"][mask].sum(),
                        take=y["take"][mask].sum(),
                        **interval(f, w, delta),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "matebudget.csv", index=False)
    print(out.query("n==500").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
