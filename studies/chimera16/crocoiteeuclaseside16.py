"""Evaluate both turn directions jointly and combat after pooling mirrors."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasechoice16 import FILE, NAMES, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a:
        s = a["s"]
        q = a["q"]
        y = a["y"]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, no_front=~a["visible"], opener=a["u"] == z["p"][s[q]]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            combat = {k: ((p - y).mean(1)[:, 4:]) ** 2 for k, p in pp.items()}
            score(rows, d, groups, split, "combat", combat, NAMES[4:], "full")
            del pp["direct"]

            def loss(p, y=y):
                e = p[:, :, :4] - y[:, :, :4]
                return np.c_[(e**2).mean(1), e[:, :, 3].sum(1) ** 2, (e[:, 0, 3] - e[:, 1, 3]) ** 2]

            score(
                rows,
                d,
                groups,
                split,
                "turn",
                {k: loss(p) for k, p in pp.items()},
                [*NAMES[:4], "either", "direction"],
                "full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseside.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
