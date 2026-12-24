"""How informative is first gun damage about the next kill? Retrospective only."""

import numpy as np
import pandas as pd
from crocoiteeuclasepivotevent16 import OUT, north, store


def main():
    with np.load(store("event")) as f, np.load(north("nav")) as n:
        valid = (f["kill"] >= 0) & (f["hurt"] >= 0)
        idx = np.flatnonzero(valid)
        i = idx[np.unique(n["r"][idx], return_index=True)[1]]
        delta = f["killTick"][i] - f["hurtTick"][i]
        a, b = f["hurt"][i], f["kill"][i]
        mask = (a % 25) == (b % 25)
        both = a == b
        trade = f["tradeTick"][i] > 0
        rows = []
        for name, v in dict(
            all=delta >= -1e6,
            tied=delta == 0,
            positive=delta > 0,
            quarter=(delta > 0) & (delta <= 16),
            short=(delta > 16) & (delta <= 64),
            long=delta > 64,
            wait=delta > 32,
        ).items():
            rows.append(
                dict(
                    scope=name,
                    n=v.sum(),
                    same=(v & both).sum(),
                    reverse=(v & mask & ~both).sum(),
                    other=(v & ~mask).sum(),
                    sameCT=(v & (a % 5 == b % 5)).sum(),
                    sameT=(v & ((a % 25) // 5 == (b % 25) // 5)).sum(),
                    trade=(trade & v).sum(),
                    median=np.median(delta[v]) / 64,
                )
            )
        print("negative", (delta < 0).sum())
        pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepivotdelay.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
