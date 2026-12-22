"""Phosgenite. Does a second kill add value at matched site pressure?

Retain Value's material, site access and pressure inputs in every
branch. Add the two alternative outcome representations from Price.
Report calibration for the named model on all clocks and first per
round. All estimates are exploratory and development only.
"""

import numpy as np
import pandas as pd
from orpimentscore16 import assess
from phosgeniteprice16 import FIRE, FIRST, OUT, development, gather, groups, models, read
from phosgenitevalue16 import cues, economy, force, intervention, match, prices

FILE = OUT / "phosgenitebridge-review-local.npz"


def main():
    z, g = read()
    body, danger = force(z, cues(z), "full")
    x = np.column_stack(economy(z, body, danger))
    changes = intervention(z, body, danger)
    index = match(z)
    d = development()[0]
    frame = d.iloc[z["r"]]
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(FIRST, z, s)
        p = prices(z, cv, f, x, changes, index)
        book = gather(FIRE, z, s)
        q = models(z, g, cv, f["direct_edges"], book, x)
        p.update({k: q[k] for k in ("stage_direct", "stage_clock", "identity", "anonymous", "no_actor", "rotated")})
        p["mix"] = (p["named"] + p["identity"]) / 2
        assess(rows, z, frame, s, "win", z["win"], p, ["identity", "named"])
        print(s, [(k, round(((p[k] - z["win"]) ** 2).mean(), 7)) for k in ("named", "identity", "stage_direct")])
        if s == "strict":
            np.savez_compressed(
                FILE, r=z["r"], tick=z["tick"], named=p["named"], power=p["power"], identity=p["identity"]
            )
            for scope, ix in [("all", np.arange(len(x))), ("first", np.unique(z["r"], return_index=True)[1])]:
                for j in range(10):
                    use = ix[np.minimum(9, (10 * p["named"][ix]).astype(int)) == j]
                    if len(use):
                        rows.append(
                            dict(
                                split=s,
                                scope=scope,
                                task="calibration",
                                model="named",
                                cut=j / 10,
                                n=len(use),
                                forecast=p["named"][use].mean(),
                                observed=z["win"][use].mean(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "phosgenitebridge.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
