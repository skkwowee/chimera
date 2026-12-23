"""Check joint mortality calibration and log loss under dependence bounds."""

import numpy as np
import pandas as pd
from crocoiteeuclasejointcouple16 import NET, OUT, PAIR, development, sample, score, select, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(NET) as a, np.load(PAIR) as p:
        q = a["q"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            one, two, risk = select(a, p, key)
            dead = a[key + "full"][:, 4].astype(float)
            first, second = dead[one], dead[two]
            both = first * second
            bound = np.maximum(first + second - 1, 0)
            y = a["dead"][one] & a["dead"][two]
            region = dict(all=q >= 0, hot=risk >= 0.4)
            groups = units(dict(r=z["r"][a["s"]]), q, region)
            rates = dict(
                independent=both,
                exclusive=bound,
                half=(both + bound) / 2,
                quarter=0.75 * both + 0.25 * bound,
                strong=0.25 * both + 0.75 * bound,
            )
            costs = {}
            for name, v in rates.items():
                prob = v.clip(1e-8, 1 - 1e-8)
                costs[name] = np.c_[(v - y) ** 2, -np.log(np.where(y, prob, 1 - prob))]
            first_row = len(rows)
            score(rows, d, groups, split, "death", costs, ["brier", "nll"], "independent")
            for row in rows[first_row:]:
                mask = region[row["scope"]]
                v = rates[row["design"].split("_vs_")[0]]
                row.update(
                    reads=mask.sum(),
                    truth=y[mask].mean(),
                    expected=v[mask].mean(),
                    prior=both[mask].mean(),
                    impossible_hits=(mask & y & (v == 0)).sum(),
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointcal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
