"""Delayed contact versus immediate fight alerts for replay review."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitespodumenelead16 import FILE, NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q, s, y = a["q"], a["s"], a["y"]
        groups = units(
            dict(r=z["r"][s]),
            q,
            dict(all=q >= 0, blind=a["blind"], steps=a["step"] & a["blind"], gun=a["gun"] & a["blind"]),
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (p - y) ** 2 for k, p in pp.items()}
            score(rows, d, groups, split, "timing", {k: v[:, :2] for k, v in costs.items()}, NAMES[:2], "full")
            score(
                rows,
                d,
                groups,
                split,
                "other",
                {k: v[:, 2:] for k, v in costs.items() if k != "direct"},
                NAMES[2:],
                "full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenewarning.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
