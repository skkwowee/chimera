"""Apatite. Later decisions with a fixed half blend and clean lead.

Exploratory win comparisons against Arrival, grouping by round within
each stratum, with unchanged already-planted forecasts. Quiet isolates
the absence of a death of any cause in the next half second
on either team. This retrospective cut is never available for prediction.
Median pools the conditional updates from five models at equal rank
without tuning weights. Development only.
"""

import numpy as np
import pandas as pd
from apatiteprice16 import OUT, SPLIT, saved, setup, stats


def main():
    fr, r, first, y, panel = setup()
    z = saved()
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    np.testing.assert_array_equal(r, z["r"][u])
    quiet = z["dead"][u].min(1) > 32
    rows = []
    for s in SPLIT:
        p = panel(s)
        p["median"] = np.median([p[k] for k in ("direct", "blank", "damage", "cross", "direction")], axis=0)
        p["gate"] = np.where(first, p["direction"], p["blank_mix"])
        print(s, flush=True)
        for scope, ix in dict(first=first, all=r >= 0, later=~first, quiet=quiet, later_quiet=~first & quiet).items():
            sq = pd.DataFrame({k: (a[ix] - y[ix]) ** 2 for k, a in p.items()})
            sq["series"] = fr.series.to_numpy()[ix]
            f = sq.groupby(r[ix]).agg({**dict.fromkeys(p, "mean"), "series": "first"})
            for ref in ("arrival", "direction", "still_mix"):
                for name in ("mix", "blank_mix", "gate", "median"):
                    gap = f[ref] - f[name]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            model=name,
                            ref=ref,
                            n=len(f),
                            score=f[name].mean(),
                            base=f[ref].mean(),
                            gain=gap.mean(),
                            **stats(f, gap.to_numpy()),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apatitereview.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and model=='mix' and ref=='arrival'").to_string(index=False))


if __name__ == "__main__":
    main()
