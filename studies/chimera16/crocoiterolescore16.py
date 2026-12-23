"""Equal-round Brier for augmented pair forecasts vs unaugmented duel."""

import numpy as np
import pandas as pd
from crocoitebranchcompare16 import DUEL, g, load, m, pair
from crocoitebranchscore16 import BITS, designs, loss, price, slices
from crocoiterolenet16 import FILE


def main():
    d, z, code = load()
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = BITS[code, 5:].sum(1) - BITS[code, :5].sum(1)
    x = designs(d, z)["surviving"]
    units = slices(z)
    rows = []
    names = ["joint", "margin", "death", "win", "duel"]
    with np.load(FILE) as f, np.load(DUEL) as b:
        for k in ("r", "t", "i", "j"):
            for bank in (f, b):
                np.testing.assert_array_equal(z[k], bank[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, direct = price(x, win, delta, cv)
            err = {}
            for k in [split + "_pair"] + f.files:
                if not k.startswith(split + "_"):
                    continue
                p = (b if k.endswith("_pair") else f)[k]
                v = loss(z, p, code, win, cost)
                law, obs = pair(z, p, code)
                err[k.removeprefix(split + "_")] = np.c_[v[:, [0, 2, 3, 9]], ((law - np.eye(4)[obs]) ** 2).sum(1)]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    if k != "pair":
                        g.summarize(rows, meta, "forecast", split, scope, k + "_vs_pair", names, v, a["pair"])
                    if k in ("blank", "past", "rotate", "current"):
                        g.summarize(rows, meta, "forecast", split, scope, k + "_vs_track", names, v, a["track"])
                for k in ("track", "current", "still"):
                    g.summarize(
                        rows,
                        meta,
                        "forecast",
                        split,
                        scope,
                        "direct_vs_" + k,
                        ["win"],
                        reduce(((direct - win) ** 2)[:, None]),
                        a[k][:, [3]],
                    )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterolescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
