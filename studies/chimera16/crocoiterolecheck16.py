"""Seed replication of 50/50 win blending and cue falsification.
No stacking on held-out values. Compare a flexible direct model,
an equal blend of two direct fits, and a margin-mediated blend.
"""

import numpy as np
import pandas as pd
from crocoitebranchduel16 import MARGIN
from crocoiterolelever16 import at, designs, g, load, m, pressure, price, slices
from crocoiteroleref16 import FILE
from crocoiteroleslim16 import FILE as OLD


def main():
    d, z, code = load()
    q = np.arange(len(code))
    y = d.win.to_numpy()[z["r"]].astype(float)
    x = designs(d, z)["surviving"]
    units = slices(z)
    alive = z["live"].copy()
    alive[q, z["j"]] = z["dmg"] < at(z, -1)[q, z["j"], 5]
    nt, nc = alive[:, :5].sum(1), alive[:, 5:].sum(1)
    x2 = np.c_[x, pressure(nt, nc), nt - nc]
    table = np.eye(11)[MARGIN.astype(int) + 5]
    rows = []

    def losses(p):
        return np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-9)), p - y]

    with np.load(FILE) as f, np.load(OLD) as old:
        for k in ("r", "t", "i", "j"):
            for b in (f, old):
                np.testing.assert_array_equal(z[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, direct = price(x, y, MARGIN[code], cv)
            wide = np.zeros(len(y))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(x2, tr)
                wide[te] = m.expit(st(x2[te]) @ m.logistic(train, y[tr], penalty=120))
            err = dict(direct=losses(direct), wide=losses(wide), directmix=losses((wide + direct) / 2))
            margins = {}
            for key in ["minimal"] + [k[len(split) + 1 :] for k in f.files if k.startswith(split + "_")]:
                p = (old if key == "minimal" else f)[split + "_" + key] @ table
                margins[key] = ((p - table[code]) ** 2).sum(1, keepdims=True)
                estimate = (p * cost).sum(1)
                err[key] = losses((estimate + direct) / 2)
                if key == "lean":
                    err["mediated"] = losses(estimate)
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                for group, values, labels in (("win", err, ["brier", "nll", "bias"]), ("margin", margins, ["brier"])):
                    v = {k: reduce(w) for k, w in values.items()}
                    for k, a in v.items():
                        if k != "lean":
                            g.summarize(rows, meta, group, split, scope, k + "_vs_lean", labels, a, v["lean"])
                    if scope == "round":
                        print(split, group, {k: round(float(a[:, 0].mean()), 6) for k, a in v.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterolecheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
