"""Paired motion controls at three post-kill landmarks."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflanklag16 import DELAYS, FILE, read
from crocoiteeuclaseflankscore16 import DATA, OUT, SPLITS, development, evaluate, plans, sample


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(DATA) as data, np.load(FILE) as f:
        b = dict(data)
        for delay in DELAYS:
            r, _ = read(z, b, delay)
            np.testing.assert_array_equal(r["s"], f[str(delay) + "_s"])
            plan, known = plans(z, r)
            for split in SPLITS:
                key = str(delay) + "_" + split + "_"
                bank = {k[len(key) :]: f[k] for k in f if k.startswith(key)}
                block = []
                evaluate(
                    block,
                    d,
                    ({"all": plan["all"]}, known),
                    r,
                    split,
                    bank,
                    dict(full=list(bank), move=["wrong", "history"]),
                )
                rows.extend(dict(delay=delay, **x) for x in block)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflanktiming.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
