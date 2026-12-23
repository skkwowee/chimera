"""Does revising a projected duel change the opening round forecast?
Fixed log-odds updates to held probabilities. No second-stage fit."""

import numpy as np
import pandas as pd
from crocoiteazuritecal16 import FILE as CAL
from crocoiteazuriteduel16 import GRID, OUT, development, sample
from crocoitebondscore16 import score, units
from crocoitelapisfactor16 import FILE
from crocoitelapisrace16 import FILE as RACE
from scipy.special import expit, logit


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(CAL) as c, np.load(RACE) as race:
        s = a["s"]
        ix = b["ix"]
        np.testing.assert_array_equal(c["s"][ix], s)
        q = a["q"]
        sign = np.where(a["u"] < 5, 1.0, -1.0)
        y = d.win.to_numpy()[z["r"][s]]

        def aggregate(val):
            return np.bincount(q, weights=sign * val)

        for split in ("strict", "teams", "maps"):
            key = split + "_"
            p = a[key + "mute"]
            delta = p - a[key + "base"]
            np.testing.assert_array_equal(race["q"], q)
            rev = np.searchsorted(q * 100 + a["u"] * 10 + a["v"], q * 100 + a["v"] * 10 + a["u"])
            racep = race[key + "direct"]
            first = aggregate((racep[:, 1] + racep[rev, 2]) / 2 - p[:, 5])
            kill = aggregate(delta[:, 8])
            untaken = aggregate(delta[:, 9])
            hit = aggregate(delta[:, 4])
            support = aggregate(p[:, 9] - a[key + "solo"][:, 9])
            visible = aggregate(delta[:, 0])
            hidden = aggregate(delta[:, 8] * (~a["visible"]))
            pulse = aggregate(a[key + "full"][:, 8] - a[key + "mute"][:, 8])
            groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0, large=abs(kill) >= 0.1))
            for kind in ("pathfit", "directfit"):
                base = logit(c[key + kind][ix].clip(1e-7, 1 - 1e-7))
                diffs = dict(
                    base=kill * 0,
                    kill=kill,
                    shrink=0.5 * kill,
                    reverse=-kill,
                    hidden=hidden,
                    safe=untaken,
                    team=support,
                    sight=visible,
                    damage=hit,
                    cues=pulse,
                    race=first,
                    trade=aggregate(delta[:, 10]),
                    opening=aggregate(delta[:, 5]),
                )
                costs = {k: (expit(base + v) - y)[:, None] ** 2 for k, v in diffs.items()}
                score(rows, d, groups, split, kind, costs, ["win"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapisshift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
