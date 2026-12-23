"""Reprice each gun death using the forecast of a return on this killer.
No event after death or pose at death enters the decision."""

import numpy as np
import pandas as pd
from crocoiteeuclasecoveranswer16 import FILE, OUT, aggregate, development, sample, score, units
from crocoitephenakiteroll16 import RAW
from crocoitephenakitescore16 import PRICE, odds
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as pr, np.load(RAW) as b:
        s, q, h, u, v = a["s"], a["q"], a["h"], a["u"], a["v"]
        for f in (b, pr):
            np.testing.assert_array_equal(s, f["s"])
        x = b["x"]
        before = x[q, h, :, 5].copy()
        now = before.copy()
        ix = np.arange(len(q))
        now[ix, u] = 0
        diff = (now - x[q, 0, :, 5]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
        sign = np.where(u < 5, 1.0, -1.0)
        amount = sign * now[ix, v] / 100
        win = pr["y"][q]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, first=a["off"] <= 96, healthy=now[ix, v] >= 65))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(pr[key + "combat"])[q] + diff
            pp = {k[len(key) :]: aggregate(a, a[k][:, 0].astype(float)) for k in a.files if k.startswith(key)}
            p = pp["full"]
            rates = {k: r * amount for k, r in pp.items()}
            rates.update(
                base=amount * 0,
                fixed=0.2 * amount,
                reverse=-p * amount,
                unit=sign * p,
                half=amount * p * 0.5,
                innovation=amount * (p - 0.2),
                centered=sign * (p - 0.2),
            )
            costs = {k: ((expit(base + v) - win) ** 2)[:, None] for k, v in rates.items()}
            for ref in ("base", "full", "innovation"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecovervalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
