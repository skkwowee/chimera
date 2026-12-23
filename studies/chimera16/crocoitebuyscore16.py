"""Equal-round forecast comparison. Keep identical seed, feature
width and training settings for the padded baseline and controls.
"""

import numpy as np
import pandas as pd
from crocoiteaidarmor16 import designs
from crocoiteaidscore16 import NAMES, data, g, groups, loss, m, price, truth
from crocoitebuynet16 import FILE


def main():
    d, z, bank = data(FILE)
    events = truth(z)
    x = designs(z)["armed"]
    win = d.win.to_numpy()[z["r"]]
    units = groups(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost, direct = price(x, win, events[1], cv)
        pred = {name.removeprefix(split + "_"): p for name, p in bank.items() if name.startswith(split + "_")}
        err = {name: loss(z, p, events, win, cost) for name, p in pred.items()}
        for scope, (r, reduce) in units.items():
            meta = d.iloc[r].reset_index(drop=True)
            scores = {name: reduce(v) for name, v in err.items()}
            for name, v in scores.items():
                if name != "combined":
                    g.summarize(rows, meta, "brier", split, scope, name + "_vs_combined", NAMES, v, scores["combined"])
            g.summarize(rows, meta, "brier", split, scope, "base_vs_focus", NAMES, scores["base"], scores["focus"])
            g.summarize(
                rows,
                meta,
                "brier",
                split,
                scope,
                "direct_vs_combined",
                ["win"],
                reduce(((direct - win) ** 2)[:, None]),
                scores["combined"][:, [-1]],
            )
            if scope == "round":
                print(split, {k: v.mean(0)[[1, 3, 6]].round(5).tolist() for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuyscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
