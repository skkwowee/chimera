"""Equal-round forecast comparison. Keep identical seed, feature
width and training settings for the padded baseline and controls.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import NAMES, data, g, groups, loss, m, plans, price, truth
from crocoitebuystrata16 import slices
from crocoitec4focus16 import models
from crocoiteechokill16 import FILE


def main():
    d, z, bank = data(FILE)
    events = truth(z)
    a = models(d, z)
    x = np.c_[a["clock"], a["both"][:, -8:]]
    win = d.win.to_numpy()[z["r"]]
    units = groups(z)
    units["balanced"] = plans(z, slices(d, z)["balanced"])["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost, direct = price(x, win, events[1], cv)
        pred = {name.removeprefix(split + "_"): p for name, p in bank.items() if name.startswith(split + "_")}
        err = {name: loss(z, p, events, win, cost) for name, p in pred.items()}
        for scope, (r, reduce) in units.items():
            meta = d.iloc[r].reset_index(drop=True)
            scores = {name: reduce(v) for name, v in err.items()}
            for name, v in scores.items():
                if name != "full":
                    g.summarize(rows, meta, "brier", split, scope, name + "_vs_full", NAMES, v, scores["full"])
            if split == "strict":
                g.summarize(rows, meta, "brier", split, scope, "base_vs_track", NAMES, scores["base"], scores["track"])
            g.summarize(
                rows,
                meta,
                "brier",
                split,
                scope,
                "direct_vs_full",
                ["win"],
                reduce(((direct - win) ** 2)[:, None]),
                scores["full"][:, [-1]],
            )
            if scope == "round":
                print(split, {k: v.mean(0)[[1, 3, 6]].round(5).tolist() for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechovalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
