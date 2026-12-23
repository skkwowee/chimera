"""Does predicted return risk above the fold rate add to combat value?
This fixed adjustment can double count damage within one second."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclaseduelistscore16 import NET, pack
from crocoiteeuclaseechoreturn16 import FILE, GRID, OUT, TIME, TRADE, development, rates, risks, sample, score, units
from scipy.special import expit


def main():
    rows = []
    d = development()[0]
    z = sample()
    with np.load(FILE) as a, np.load(GRID) as b, np.load(TRADE) as p, np.load(TIME) as f, np.load(NET) as n:
        q = a["q"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, active=a["duels"] > 0))
        for split, rate, _ in rates(z, d, b, f):
            key = split + "_"
            pp = risks(f, p, key, rate)
            anchor = a[key + "combat"] - pack(a, n[key + "one"][:, 0]) @ SIDE
            win = a["win"]
            values = {"base": anchor}
            for k, cols in [
                ("branch", [1]),
                ("clock", [1, 2, 3]),
                ("wide", [1, 2, 3]),
                ("joint", [1, 2, 3, 6]),
                ("lag", [1, 4, 5]),
                ("view", [1, 6]),
            ]:
                v = pp[k]
                for col in cols:
                    name = k + "_" + ["kill", "trade", "early", "late", "fast", "slow", "exposed"][col]
                    shift = pack(a, v[:, col] - rate[:, col - 1] * v[:, 0]) @ SIDE
                    values[name] = anchor - shift
                    values[name + "_reverse"] = anchor + shift
            costs = {k: np.c_[(expit(v) - win) ** 2, np.logaddexp(0, v) - win * v] for k, v in values.items()}
            score(rows, d, plan, split, "price", costs, ["win", "nll"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseechoprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
