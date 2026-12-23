"""Does predicted return risk above the fold rate add to combat value?
This fixed adjustment can double count damage within one second."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclaseduelistreturn16 import FILE, GRID, OUT, TRADE, development, rates, risks, sample, score, units
from crocoiteeuclaseduelistscore16 import NET, pack
from scipy.special import expit


def main():
    rows = []
    d = development()[0]
    z = sample()
    with np.load(FILE) as a, np.load(GRID) as b, np.load(TRADE) as f, np.load(NET) as n:
        q = a["q"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, active=a["duels"] > 0))
        for split, rate in rates(z, d, b, f["y"]):
            key = split + "_"
            pp = risks(f, key, rate)
            anchor = a[key + "combat"] - pack(a, n[key + "one"][:, 0]) @ SIDE
            win = a["win"]
            values = {"base": anchor}
            for k in ("branch", "full_linked", "seven_linked"):
                v = pp[k]
                shift = pack(a, v[:, 6] - rate * v[:, 2]) @ SIDE
                values[k] = anchor - shift
                values[k + "_half"] = anchor - 0.5 * shift
                values[k + "_reverse"] = anchor + shift
            costs = {k: np.c_[(expit(v) - win) ** 2, np.logaddexp(0, v) - win * v] for k, v in values.items()}
            score(rows, d, plan, split, "price", costs, ["win", "nll"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelistprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
