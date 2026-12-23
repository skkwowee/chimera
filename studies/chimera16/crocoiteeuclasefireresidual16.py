"""Measure how the raw fire flags move expected losses by observed shot type.
Descriptive player reads with repeated rounds. No causal interpretation."""

import numpy as np
import pandas as pd
from crocoiteeuclasefirehistory16 import FILE as HISTORY
from crocoiteeuclasefirescore16 import FILE, GRID, NET, OUT, ensemble


def main():
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(HISTORY) as h:
        q = b["q"]
        t, u = a["t"], a["u"]
        v = h["own"]
        shoot = v[:, :, [2, 5]].max((1, 2)) > 0
        landed = v[:, :, [1, 4]].max((1, 2)) > 0
        hit = v[:, :, [0, 3]].max((1, 2)) > 0
        taken = b["x"][:, :, [14, 15]].max((1, 2)) > 0
        opponent = h["rival"][:, :, [2, 5]].max((1, 2)) > 0
        exposed = b["x"][:, :, 59].max(1) > 0
        truth = a["actual"][t, u]
        hp = a["hp"][t, u]
        y = b["y"]
        masks = dict(
            all=q >= 0,
            firing=shoot,
            no_fire=~shoot,
            damage=shoot & landed,
            miss=shoot & ~landed,
            duel=shoot & hit,
            defending=~shoot & taken,
            opponent=~shoot & opponent,
            mutual=shoot & opponent,
            hidden=shoot & ~exposed,
            exposed=shoot & exposed,
        )
        for split in ("strict", "teams", "maps"):
            bank = ensemble(f, split + "_", ("full", "noshot", "actor", "rival"))
            for name, filter_ in masks.items():
                for mode, p in bank.items():
                    m = p.mean(0)
                    err = hp * m[:, 0] - truth
                    rows.append(
                        dict(
                            split=split,
                            group=name,
                            mode=mode,
                            n=filter_.sum(),
                            rounds=len(np.unique(q[filter_])),
                            forecast=(hp * m[:, 0])[filter_].mean() * 100,
                            observed=truth[filter_].mean() * 100,
                            mse=np.mean(err[filter_] ** 2),
                            kill=m[filter_, 2].mean(),
                            actual_kill=y[filter_, 0].mean(),
                            death=m[filter_, 1].mean(),
                            actual_death=y[filter_, 1].mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefireresidual.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
