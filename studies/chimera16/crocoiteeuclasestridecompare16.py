"""Contrasts for motion residuals and opposing damage supervision."""

import numpy as np
import pandas as pd
from crocoiteeuclasecuesource16 import FILE as OLD
from crocoiteeuclasefirescore16 import ensemble
from crocoiteeuclasestrideedge16 import FILE, GRID, NET, OUT, SPLITS, compare, development, sample, score, units
from crocoiteeuclasestrideresidual16 import FILE as RESIDUAL
from crocoiteeuclasestrideresidual16 import MODES


def forecasts(f, c, r, key):
    pp = {k: r[key + k] for k in MODES}
    pp.update({k: f[key + k][:, :3] for k in ("base", "swing", "source", "direct")})
    pp["foot"] = ensemble(c, key, ("foot",))["foot"].mean(0)
    return pp


def main():
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(RESIDUAL) as r, np.load(OLD) as c:
        rows = compare(
            a,
            b,
            z,
            d,
            lambda key: forecasts(f, c, r, key),
            dict(
                base=list(MODES),
                swing=["individual", "double", "direct", "source"],
                residual=["raw", "fitted", "rotate", "foot"],
            ),
        )
        q = b["q"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0))
        steps = r["steps"]
        for split in SPLITS:
            costs = {k: (r[split + "_" + k] - steps) ** 2 for k in ("mean", "forecast")}
            score(rows, d, plan, split, "steps", costs, ["last", "prior"], "mean")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasestridecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
