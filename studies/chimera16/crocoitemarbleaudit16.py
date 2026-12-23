"""Round-balanced Brier costs for movement and engagement."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoitemarbleface16 import FILE
from crocoitemarblenet16 import NAMES, OUT, development, sample


def plans(z, a):
    s = a["s"]
    q, w = a["q"], a["w"]
    winner = z["p"][s[q]] // 5 == w // 5
    return units(
        dict(r=z["r"][s]),
        q,
        dict(
            all=q >= 0,
            defense=w >= 5,
            attack=w < 5,
            down=~winner,
            quiet=(w >= 5) & (a["seen"] == 0) & (z["p"][s[q]] != w),
        ),
    )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        groups = plans(z, a)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            costs = {k[len(key) :]: (a[k].astype(float) - a["y"]) ** 2 for k in a.files if k.startswith(key)}
            score(rows, d, groups, split, "movement", costs, NAMES, "face")
    pd.DataFrame(rows).to_csv(OUT / "crocoitemarbleaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
