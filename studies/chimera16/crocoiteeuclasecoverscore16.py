"""Separate predicting the death from predicting the answer."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclasecoverlabel16 import NAMES, OUT
from crocoiteeuclasecovernet16 import FILE, development, sample


def rate(p):
    return p[:, 1] / (p[:, 1] + p[:, 2]).clip(1e-9)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q, s, y = a["q"], a["s"], a["y"]
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, blind=a["blind"], exposed=~a["blind"]))
        deaths = units(meta, q, dict(deaths=y[:, 0] > 0, unseen=(y[:, 0] > 0) & a["blind"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (v - y) ** 2 for k, v in pp.items()}
            score(rows, d, groups, split, "actor", {k: p[:, :3] for k, p in costs.items()}, NAMES[:3], "full")
            score(
                rows,
                d,
                groups,
                split,
                "actor",
                {k: p[:, 3:] for k, p in costs.items() if k != "direct"},
                NAMES[3:],
                "full",
            )
            rr = {k: rate(p) for k, p in pp.items()}
            rr["fixed"] = np.full(len(q), 0.2)
            score(
                rows,
                d,
                deaths,
                split,
                "conditional",
                {k: ((p - y[:, 1]) ** 2)[:, None] for k, p in rr.items()},
                ["returned"],
                "full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecoverscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
