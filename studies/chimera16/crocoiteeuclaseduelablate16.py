"""Hold each ensemble marginal exactly fixed and reprice only dependence."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelcompare16 import (
    FILE,
    NET,
    OUT,
    RISK,
    THIRD,
    development,
    dist,
    forecasts,
    loss,
    sample,
    score,
    units,
)
from crocoiteeuclaseduelrisk16 import odds


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(RISK) as a, np.load(THIRD) as b, np.load(NET) as f, np.load(FILE) as joint:
        q = a["q"]
        for split in ("strict", "teams", "maps"):
            truth, pp = forecasts(a, b, f, joint, split)
            groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, hot=a[split + "_risk"] >= 0.4))
            for name in ("mix", "joint"):
                p = pp[name]
                p = p / p.sum(1, keepdims=True)
                x = p[:, 2] + p[:, 3]
                y = p[:, 1] + p[:, 3]
                independent = x * y
                low = np.maximum(x + y - 1, 0)
                choices = dict(
                    model=p,
                    independent=dist(x, y, independent),
                    strong=dist(x, y, 0.25 * independent + 0.75 * low),
                    fixed=dist(x, y, odds(x, y, 0.1)),
                )
                for m in choices.values():
                    np.testing.assert_allclose(m[:, 2] + m[:, 3], x, atol=1e-7)
                    np.testing.assert_allclose(m[:, 1] + m[:, 3], y, atol=1e-7)
                score(
                    rows,
                    d,
                    groups,
                    split,
                    name,
                    {k: loss(v, truth)[:, :4] for k, v in choices.items()},
                    ["joint", "nll", "both", "neither"],
                    "model",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelablate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
