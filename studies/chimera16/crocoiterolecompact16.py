"""Score sparse aim models with shared casualty pricing and direct controls."""

import numpy as np
import pandas as pd
from crocoitebranchduel16 import FILE as PAIR
from crocoitebranchduel16 import MARGIN
from crocoitebranchscore16 import BITS, designs, g, load, m, price, slices
from crocoiterolenet16 import FILE as FULL
from crocoiteroleslim16 import FILE


def main():
    d, z, code = load()
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = MARGIN[code]
    x = designs(d, z)["surviving"]
    units = slices(z)
    rows = []
    names = ["joint", "margin", "death", "win"]
    table = np.c_[np.eye(11)[MARGIN.astype(int) + 5], BITS]
    obs = table[code]
    q = np.arange(len(code))
    with np.load(FILE) as f, np.load(FULL) as b, np.load(PAIR) as a:
        for k in ("r", "t", "i", "j"):
            for bank in (f, b, a):
                np.testing.assert_array_equal(z[k], bank[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, direct = price(x, win, delta, cv)
            err = {}
            for k in ["pair", "still"] + [j[len(split) + 1 :] for j in f.files if j.startswith(split + "_")]:
                p = (a if k == "pair" else b if k == "still" else f)[split + "_" + k]
                stat = p @ table
                v = (stat - obs) ** 2
                pred = (stat[:, :11] * cost).sum(1)
                err[k] = np.c_[
                    (p * p).sum(1) + 1 - 2 * p[q, code],
                    v[:, :11].sum(1),
                    v[:, 11:].sum(1) / z["live"].sum(1),
                    (pred - win) ** 2,
                ]
                if k in ("minimal", "track"):
                    err["blend" + k] = (((pred + direct) / 2 - win) ** 2)[:, None]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a0 = {k: reduce(v) for k, v in err.items()}
                for k, v in a0.items():
                    for ref in ("minimal", "track"):
                        if k != ref and not k.startswith("blend"):
                            g.summarize(rows, meta, "sparse", split, scope, k + "_vs_" + ref, names, v, a0[ref])
                    if k in ("minimal", "track", "blendminimal", "blendtrack"):
                        g.summarize(
                            rows,
                            meta,
                            "sparse",
                            split,
                            scope,
                            "direct_vs_" + k,
                            ["win"],
                            reduce(((direct - win) ** 2)[:, None]),
                            v[:, [-1]],
                        )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a0.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterolecompact.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
