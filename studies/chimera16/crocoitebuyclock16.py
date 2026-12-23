"""Independent seeds on the same development set. Assess whether
the plant task adds more than an unrelated auxiliary. Compare site
ownership, cue families and auxiliary horizon. No forecasts from the
short and long models are scored against the 12 second plant target.
"""

import numpy as np
import pandas as pd
from crocoiteaidarmor16 import designs
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuynet16 import FILE as ROSTER
from crocoitebuysite16 import target
from crocoitebuystrata16 import slices
from crocoitebuytest16 import FILE


def main():
    d, z, bank = data(FILE)
    win = d.win.to_numpy()[z["r"]].astype(float)
    lag = target(z)
    plant = (lag <= 768).astype(float)
    delta = truth(z)[1]
    units = groups(z)
    for key, mask in slices(d, z).items():
        if key in ("balanced", "missing_uneven", "all_armored", "equal"):
            units[key] = plans(z, mask)["round"]
    x = designs(z)["armed"]
    rows = []
    with np.load(ROSTER) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = {k.removeprefix(split + "_"): v for k, v in bank.items() if k.startswith(split + "_")}
            cost, _ = price(x, win, delta, cv)
            roster = (cost * f[split + "_combined"][:, 10:21]).sum(1)
            scores = {k: v[:, 0] for k, v in p.items()}
            scores.update(roster=roster, blend=(roster + p["route"][:, 0]) / 2)
            for scope, (r, reduce) in units.items():
                err = {k: reduce(((v - win) ** 2)[:, None]) for k, v in scores.items()}
                meta = d.iloc[r].reset_index(drop=True)
                for k, v in err.items():
                    if k != "route":
                        g.summarize(rows, meta, "value", split, scope, k + "_vs_route", ["win"], v, err["route"])
                g.summarize(rows, meta, "value", split, scope, "roster_vs_blend", ["win"], err["roster"], err["blend"])
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
                if scope not in ("round", "first", "closed", "balanced"):
                    continue
                for key, v in p.items():
                    if v.shape[1] < 2 or key in ("short", "long", "route"):
                        continue
                    g.summarize(
                        rows,
                        meta,
                        "timing",
                        split,
                        scope,
                        key + "_vs_route",
                        ["plant"],
                        reduce(((v[:, 1] - plant) ** 2)[:, None]),
                        reduce(((p["route"][:, 1] - plant) ** 2)[:, None]),
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuyclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
