"""Test direct and conditional wins for each plant horizon.
All scores use only predicted two-second margins in held folds.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans
from crocoitebuysite16 import target
from crocoitebuystrata16 import slices
from crocoitec4net16 import FILE


def main():
    d, z, bank = data(FILE)
    y = d.win.to_numpy()[z["r"]].astype(float)
    lag = target(z)
    units = groups(z)
    units["balanced"] = plans(z, slices(d, z)["balanced"])["round"]
    rows = []
    for split in ("strict", "teams", "maps"):
        for sec in (12, 6, 24):
            p = {
                k.removeprefix(split + "_").removesuffix(str(sec)): v
                for k, v in bank.items()
                if k.startswith(split + "_") and k.endswith(str(sec))
            }
            label = np.c_[y, lag <= 64 * sec, y]
            for scope, (r, reduce) in units.items():
                err = {k: reduce((v - label[:, : v.shape[1]]) ** 2) for k, v in p.items()}
                meta = d.iloc[r].reset_index(drop=True)
                for k, v in err.items():
                    w = v.shape[1]
                    if k != "route":
                        g.summarize(
                            rows,
                            meta,
                            "plant" + str(sec),
                            split,
                            scope,
                            k + "_vs_route",
                            ["win", "plant", "mix"][:w],
                            v,
                            err["route"][:, :w],
                        )
                    if w == 3:
                        g.summarize(
                            rows,
                            meta,
                            "plant" + str(sec),
                            split,
                            scope,
                            k + "_win_vs_mix",
                            ["win"],
                            v[:, [0]],
                            v[:, [2]],
                        )
                if scope == "round":
                    print(split, sec, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4score.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
