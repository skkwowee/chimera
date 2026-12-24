"""Evaluate turns strictly after the kill in the presence of a living covering teammate."""

import numpy as np
import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, spool, store
from crocoiteeuclasebraidfit16 import data, folds
from crocoiteeuclasequiverscore16 import compare


def main():
    b, d, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    h = read("data", store)
    p = read("turn", store)
    i, _j = f["i"], f["j"]
    r = o["r"][i]
    lag = o["lag"][i]
    keep = o["core"][i] & (lag <= 32)
    rows = []

    has = o["live"].reshape(-1, 2, 5).sum(2)[i, o["u"][i] // 5] > 1
    labels = ["safe", "lost"]
    y = np.c_[h["safe"], h["lost"]]
    for k, _, _ in folds(b, o["src"][i]):
        values = {
            name: (np.column_stack([p[k + name + z] for z in labels]) - y) ** 2
            for name in ["space", "initial", "turn", "move", "swap", "cue", "fake"]
        }
        tests = [
            ("initial", "space"),
            ("turn", "initial"),
            ("turn", "move"),
            ("turn", "swap"),
            ("cue", "turn"),
            ("cue", "fake"),
        ]
        for scope, mask in [
            ("all", keep),
            ("cover", keep & has),
            ("multiple", keep & has & f["multiple"]),
            ("half", keep & has & (lag == 32)),
        ]:
            compare(rows, d, r, mask & (lag > 0), -1, scope, k[:-1], values, tests, labels)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidreaction.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
