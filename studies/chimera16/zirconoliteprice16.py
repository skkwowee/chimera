"""Zirconolite. Does inferred support improve on the ten-slot graph?

First comparison on signed role scores for the living players outside
the original duel plus count and round forecasts for the whole window.
Use identical prices across all controls and refit within each split.
Development spectator data only.
"""

import numpy as np
import pandas as pd
from tourmalinitenet16 import path as route
from tourmaliniteprice16 import OUT, actors, bank, bootstrap, common, counts, development, prices, read, score
from zirconolitenet16 import MAIN, SPLITS, TEST, path


def main():
    z = bank()
    design = common(z)
    slot = np.arange(10)[None, :]
    other = z["ten_live"] & (slot != z["v"][:, None]) & (slot != z["ten_k"][:, None])

    def measure(p, rate, late):
        obj = score(z, p, truth, rate, late)
        e = (actors(p)[:, :, :12] - z["ten_y"]) ** 2
        for name, c in (("shot", 3), ("fast_hit", 5), ("hit", 6), ("kill_safe", 8), ("trade_safe", 10)):
            obj[name + "_rest"] = (e[:, :, c] * other).sum(1) / other.sum(1).clip(1)
        return obj

    stat = bootstrap(development()[0], z["r"])
    truth = counts(z["ten_live"], z["ten_y"][:, :, 2].astype(float), z["side"])
    rows = []
    for s in SPLITS:
        _, rate = prices(z, s, design)
        _, late = prices(z, s, design, (3, 4, 5, 9, 10, 11))
        first = read(z, route(s, "route"))
        prior = measure(first, rate, late)
        allp = dict(route=prior)
        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            allp[k] = measure(p, rate, late)
        for key in ("pooled", "own", "prior"):
            for ref, x in allp.items():
                if key == ref or (key != "pooled" and ref not in ("empty", "prior")):
                    continue
                for task, b in x.items():
                    a = allp[key][task]
                    if task in ("win", "project"):
                        b = (b - z["win"]) ** 2
                        a = (a - z["win"]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            task=task,
                            model=key,
                            ref=ref,
                            n=len(a),
                            base=b.mean(),
                            score=a.mean(),
                            **stat(b - a),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zirconoliteprice.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and task=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
