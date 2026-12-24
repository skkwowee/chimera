"""Post-kill Brier scores with equal round mass and series resampling."""

import numpy as np
import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, spool, store
from crocoiteeuclasebraidfit16 import data, designs, folds
from crocoiteeuclasequiverscore16 import compare


def main():
    b, d, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    h = read("data", store)
    p = read("fit", store)
    i, _j = f["i"], f["j"]
    r = o["r"][i]
    lag = o["lag"][i]
    keep = o["core"][i] & (lag <= 32)
    rows = []

    for k, _, _ in folds(b, o["src"][i]):
        values = {}
        labels = ["reply", "lost", "safe", "survive", "late", "joint10", "joint100"]
        y = np.column_stack([f["reply"], h["lost"], h["safe"], h["safe"], h["late"], h["late"], h["late"]])
        for name, _ in designs(o, f, h):
            probs = np.column_stack([p[k + name + z] for z in labels])
            values[name] = (probs - y) ** 2
        tests = (
            [(name, "now") for name in values if name != "now"]
            + [("cover", name) for name in ["pair", "wrong", "stale"]]
            + [("shape", "pair")]
        )
        for scope, mask in [
            ("all", keep),
            ("multiple", keep & f["multiple"]),
            ("first", keep & (lag == 0)),
            ("half", keep & (lag == 32)),
        ]:
            compare(rows, d, r, mask, -1, scope, k[:-1], values, tests, labels)
        for name in values:
            err = values[name]
            cols = {"direct": err[:, [4, 2]], "factor": err[:, [6, 3]], "light": err[:, [5, 3]]}
            compare(
                rows,
                d,
                r,
                keep,
                -1,
                name,
                k[:-1],
                cols,
                [("factor", "direct"), ("light", "direct")],
                ["timely", "survival"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
