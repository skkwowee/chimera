"""Decompose squared error of a signed margin distribution by reflection.
An even change moves probability between magnitudes. An odd change moves
mass between opposite signs. Neither component alone need be a forecast."""

import numpy as np
import pandas as pd
from crocoiteeuclasekyaniteeval16 import BOARD, OUT, SPLITS, dual, load, mix, score, shot, targets


def losses(mass, y, board, win):
    error = mass - y
    even = (error + error[:, ::-1]) / 2
    odd = error - even

    def sq(v):
        return (v * v).sum(1)

    np.testing.assert_allclose(sq(error), sq(even) + sq(odd), atol=1e-12)
    # Oracle board loss is shared. Allocate interaction equally between components.
    actual = (board * y).sum(1) - win
    err = (board * error).sum(1)
    a = (board * even).sum(1)
    c = (board * odd).sum(1)
    winloss = (actual + err) ** 2
    vol = a * (2 * actual + err)
    direction = c * (2 * actual + err)
    np.testing.assert_allclose(winloss, actual**2 + vol + direction, atol=1e-12)
    return np.c_[sq(error), 2 * sq(even) - error[:, 5] ** 2, sq(even), sq(odd), winloss, vol, direction]


def main():
    b, z, d, plan = load()
    y = targets(b)[1]
    rows = []
    with np.load(BOARD) as f:
        for split in SPLITS:
            key = split + "_"
            values = {}
            for bank, prefix, names in [
                (shot, "s", shot.MODES),
                (mix, "m", ["clock", "selector"]),
                (dual, "d", ["base", "clock", "selector", "full"]),
            ]:
                with np.load(bank.FILE) as a:
                    for name in names:
                        values[prefix + name] = losses(a[key + name][:, 10:21], y, f[key + "base_table"], b["win"])
            for ref, alts in dict(
                szero=list(values), dbase=["dclock", "dselector", "dfull"], sshot=["swrong", "sstale", "scount"]
            ).items():
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "price",
                    {k: values[k] for k in [ref, *alts]},
                    ["pmf", "absolute", "even", "odd", "win", "volatility", "direction"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyaniteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
