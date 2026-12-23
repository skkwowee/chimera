"""Conditional route progress, survival decomposition and round win."""

import numpy as np
import pandas as pd
from crocoiteeuclasecovermotion16 import FILE, SITE, development, sample
from crocoiteeuclasecovernet16 import FILE as COVER
from crocoitephenakitescore16 import OUT, PRICE, STATE, odds, score, units
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(SITE) as b, np.load(COVER) as c, np.load(PRICE) as pr, np.load(STATE) as st:
        s, q, j, u = a["s"], a["q"], a["j"], a["u"]
        for f in (b, c, st, pr):
            np.testing.assert_array_equal(s, f["s"])
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, survived=a["survive"]))
        now = a["current"][:, 0]
        linear = a["project"][:, 0]
        anchor = 0.5 * (now + linear)
        target = a["target"]
        r, t = np.where(st["ok"][:, 1:])
        win = pr["y"][r]
        hp = st["hp"]
        delta = (hp[r, t] - hp[r, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
        panel = units(meta, r, dict(all=r >= 0, first=t == 0, later=t > 0))

        def total(v):
            return np.bincount(3 * q + j, weights=np.where(u < 5, 1.0, -1.0) * v, minlength=3 * len(s)).reshape(-1, 3)[
                r, t
            ]

        for split in ("strict", "teams", "maps"):
            key = split + "_"
            p = b[key + "full"]
            alive = 1 - p[:, 9]
            residual = a[key + "full"][:, 0]
            rates = dict(
                adjusted=alive * anchor,
                raw=p[:, 8],
                anchor=anchor,
                linear=linear,
                still=now,
                residual=alive * residual,
                simple=alive * a[key + "full"][:, 1],
                level=alive * a[key + "full"][:, 2],
                direct=alive * a[key + "direct"][:, 0],
                blend=alive * 0.5 * (anchor + residual),
            )
            score(
                rows,
                d,
                groups,
                split,
                "access",
                {k: ((v - target) ** 2)[:, None] for k, v in rates.items()},
                ["access"],
                "adjusted",
            )
            base = odds(pr[key + "combat"])[r] + delta
            price = dict(
                base=base,
                reverse=base - total(residual - now),
                route=base + total(residual - now),
                anchor=base + total(anchor - now),
                adjusted=base + total(alive * anchor - now),
                joint=base + total(alive * residual - now),
                raw=base + total(p[:, 8] - now),
                entry=base + 0.25 * total(p[:, 0] - p[:, 1]),
            )
            for mode in ("full", "wrong", "none", "static"):
                v = c[key + mode]
                price[mode + "_loss"] = base - total(v[:, 2])
                price[mode + "_cover"] = base + 0.25 * total(v[:, 5] - v[:, 6])
            score(
                rows,
                d,
                panel,
                split,
                "price",
                {k: ((expit(v) - win) ** 2)[:, None] for k, v in price.items()},
                ["win"],
                "base",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecoverprogress.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
