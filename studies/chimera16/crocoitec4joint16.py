"""Can threat on approach add to the win model without the
additional economic and C4 features? Compare the same clock and
fixed margin forecast for present, projected and combined aim.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, price, truth
from crocoitebuynet16 import FILE
from crocoitec4focus16 import models


def main():
    d, z, bank = data(FILE)
    x = models(d, z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    units = groups(z)
    rows = []
    clock = x["clock"]
    v = x["both"][:, -8:]
    designs = dict(
        clock=clock,
        now=np.c_[clock, v[:, :4]],
        project=np.c_[clock, v[:, 4:]],
        both=np.c_[clock, v],
        wrong=np.c_[clock, v[:, :4], x["wrong"][:, -4:]],
    )
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split + "_combined"][:, 10:21]
        pred = {}
        for k, a in designs.items():
            cost, direct = price(a, win, delta, cv)
            pred[k] = np.c_[(cost * p).sum(1), direct]
        for scope, (r, reduce) in units.items():
            err = {k: reduce((a - win[:, None]) ** 2) for k, a in pred.items()}
            for k, vv in err.items():
                if k != "both":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "aim",
                        split,
                        scope,
                        k + "_vs_both",
                        ["win", "direct"],
                        vv,
                        err["both"],
                    )
            if scope == "round":
                print(split, {k: a.mean(0).round(6).tolist() for k, a in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4joint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
