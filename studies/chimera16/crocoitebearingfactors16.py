"""Matched role ablations. Include the amount of remaining crossfire."""

import numpy as np
import pandas as pd
from crocoitebearingaim16 import FILE
from crocoitebearingnet16 import FILE as SET
from crocoitebondscore16 import first, units
from crocoiteforkscore16 import OUT, context, decode, development, g, integrate, sample, score


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(SET) as b, np.load(FILE) as f:
        s, path = f["s"], f["path"]
        np.testing.assert_array_equal(path, b["path"])
        _, pressure, sign = context(z, d, 0, s)
        win = d.win.to_numpy()[z["r"][s]].astype(float)
        margin = np.array([0, 1, -1, 2, 0, 0, -2, 0])
        y = np.eye(8)[path]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        init = np.zeros(len(s), bool)
        init[first(r, z["t"][s], s >= 0, s * 0)] = True
        view = z["view"][s, 3]
        p = z["p"][s]
        lines = view[np.arange(len(s)), :, p].sum(1)
        outer = (
            view
            & ((np.arange(10)[None, :, None] != p[:, None, None]) & (np.arange(10)[None, None, :] != p[:, None, None]))
        ).any((1, 2))
        plan = units(
            dict(r=ids),
            r,
            dict(all=s >= 0, first=init, screened=lines == 0, dual=lines >= 2, parallel=outer, isolated=~outer),
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {k[len(split) + 1 :]: decode(f[k].astype(float)) for k in f.files if k.startswith(split + "_")}
            for mode in ("nav", "full", "base", "line"):
                pred["old" + mode] = decode(b[split + "_" + mode].astype(float))
            score(
                rows,
                d,
                plan,
                split,
                "path",
                {k: np.c_[((v - y) ** 2).sum(1), (v[:, 3:7].sum(1) - y[:, 3:7].sum(1)) ** 2] for k, v in pred.items()},
                ["sum", "two"],
                "face",
            )
            score(
                rows,
                d,
                plan,
                split,
                "control",
                {k: ((v - y) ** 2).sum(1, keepdims=True) for k, v in pred.items()},
                ["sum"],
                "oldnav",
            )
            direct, table = integrate(pressure, win, (tr[:, s], te[:, s]), 5 + sign * margin[path], 11)
            val = table[np.arange(len(s))[:, None], (5 + sign[:, None] * margin).astype(int)]
            odds = {k: (val * v).sum(1) for k, v in pred.items()}
            odds["direct"] = direct
            score(
                rows, d, plan, split, "price", {k: ((v - win) ** 2)[:, None] for k, v in odds.items()}, ["win"], "face"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitebearingfactors.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
