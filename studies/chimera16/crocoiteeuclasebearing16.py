"""Score direction on a fresh seed, with shot-specific controls."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclaseshot16 import FILE, development, sample


def main(bank=FILE, name="bearing"):
    d = development()[0]
    z = sample()
    rows = []
    with np.load(bank) as a:
        s = a["s"]
        q = a["q"]
        y = a["y"]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, hidden=a["hidden"] & ~a["covered"], other=a["other"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}

            def loss(p, y=y):
                e = p - y
                return np.c_[
                    (e[:, :, :4] ** 2).mean(1),
                    e[:, :, 3].sum(1) ** 2,
                    (e[:, 0, 3] - e[:, 1, 3]) ** 2,
                    e[:, :, 4:].mean(1) ** 2,
                ]

            score(
                rows,
                d,
                groups,
                split,
                "turn",
                {k: loss(p) for k, p in pp.items()},
                ["quarter", "half", "second", "first", "either", "direction", "kill", "lost", "safe"],
                "shot",
            )
    pd.DataFrame(rows).to_csv(OUT / f"crocoiteeuclase{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
