"""Matched forecasts from the same +16 reports. No observed future
outcomes enter held pricing. Predict the T win with direct, integrated
casualty margin and their untrained 50/50 mixture.
"""

import numpy as np
import pandas as pd
from crocoitebranchscore16 import price
from crocoitepulselaw16 import BITS, FILE, MARGIN, at, development, g, outcomes, sample
from crocoitepulsenet16 import FILE as NET
from crocoitepulsescore16 import m, setup
from crocoitepulsevalue16 import updated


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    code = outcomes(z)
    q = np.arange(len(code))
    live = at(z, 16)[use, :, 5] > 0
    obs = np.eye(11)[MARGIN[code].astype(int) + 5]
    dead = BITS[code]
    duel = (dead[q, b["i"]] == 0) & (dead[q, b["j"]] > 0)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    rows = []
    with np.load(FILE) as f, np.load(NET) as net:
        for key in b:
            for bank in (f, net):
                np.testing.assert_array_equal(b[key], bank[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, MARGIN[code], cv)
            err = {}
            for k in f.files:
                if not k.startswith(split + "_"):
                    continue
                v = f[k]
                p = v[:, :11]
                pred = (p * cost).sum(1)
                err[k.removeprefix(split + "_")] = np.c_[
                    v[:, -1],
                    ((p - obs) ** 2).sum(1),
                    ((v[:, 11:21] - dead) ** 2).sum(1) / live.sum(1),
                    (v[:, 21] - duel) ** 2,
                    (pred - y) ** 2,
                    ((pred + direct) / 2 - y) ** 2,
                ]
            names = ["joint", "margin", "death", "duel", "mediated", "blend"]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    if k != "full":
                        g.summarize(rows, meta, "law", split, scope, k + "_vs_full", names, v, a["full"])
                    if k in ("full", "silent", "actor", "wrong", "stale"):
                        g.summarize(
                            rows,
                            meta,
                            "law",
                            split,
                            scope,
                            "direct_vs_" + k,
                            names[-2:],
                            reduce(np.repeat(((direct - y) ** 2)[:, None], 2, axis=1)),
                            v[:, -2:],
                        )
                estimated = net[split + "_direct"][:, 1]
                g.summarize(
                    rows,
                    meta,
                    "law",
                    split,
                    scope,
                    "binary_vs_full",
                    ["duel"],
                    reduce(((estimated - duel) ** 2)[:, None]),
                    a["full"][:, [3]],
                )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulseprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
