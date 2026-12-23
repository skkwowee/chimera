"""Forecast route progress and compare simple frozen and projected baselines."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasecoversite16 import FILE, NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q, s, y = a["q"], a["s"], a["y"]
        now = a["current"][:, 0]
        proj = a["project"][:, 0]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, near=now >= 0.35, far=now < 0.35))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (v - y) ** 2 for k, v in pp.items()}
            score(
                rows,
                d,
                groups,
                split,
                "actor",
                {k: p[:, :8] for k, p in costs.items() if k != "direct"},
                NAMES[:8],
                "full",
            )
            score(rows, d, groups, split, "actor", {k: p[:, 8:] for k, p in costs.items()}, NAMES[8:], "full")
            rates = dict(
                frozen=now,
                linear=proj,
                half=(now + proj) / 2,
                full=pp["full"][:, 8],
                survival=(1 - pp["full"][:, 9]) * now,
                adjusted=(1 - pp["full"][:, 9]) * (now + proj) / 2,
            )
            score(
                rows,
                d,
                groups,
                split,
                "access",
                {k: ((v - y[:, 8]) ** 2)[:, None] for k, v in rates.items()},
                ["access"],
                "full",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecoveraccess.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
