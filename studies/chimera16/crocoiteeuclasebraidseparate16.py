"""Which components of covering pressure matter for a surviving return?"""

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
    p = read("parts", store)
    i, _j = f["i"], f["j"]
    r = o["r"][i]
    lag = o["lag"][i]
    keep = o["core"][i] & (lag <= 32)
    rows = []

    from crocoiteeuclasebraidparts16 import variants

    labels = ["reply", "lost", "safe"]
    y = np.c_[f["reply"], h["lost"], h["safe"]]
    for k, _, _ in folds(b, o["src"][i]):
        values = {name: (np.column_stack([p[k + name + z] for z in labels]) - y) ** 2 for name, _ in variants(o, f, h)}
        tests = (
            [(name, "pair") for name in values if name != "pair"]
            + [("both", name) for name in ["identity", "fake", "static", "clear", "angle"]]
            + [("cover", name) for name in ["both", "seen", "open", "blind", "clear"]]
        )
        for scope, mask in [
            ("all", keep),
            ("multiple", keep & f["multiple"]),
            ("first", keep & (lag == 0)),
            ("half", keep & (lag == 32)),
            ("updated", keep & (lag > 0)),
            ("blocked", keep & (h["cover"][:, 0] == 0)),
        ]:
            compare(rows, d, r, mask, -1, scope, k[:-1], values, tests, labels)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidseparate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
