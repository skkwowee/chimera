"""Carminite. Squared error of fractions of 100 HP, not Brier.
At decision time all scored slots are alive. Compare direct estimates
with forecasts decomposed by modelled two-second survival.
"""

import numpy as np
import pandas as pd
from carminitehp16 import FILE, damage, labels
from carminitescore16 import OLD, development, forecasts, g, m, metrics, read, risk, rotate, scopes


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    live = z["live"]
    amounts = damage(z)
    rows = []
    with np.load(OLD) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            r = risk(f, split, z)
            for h, amt in amounts.items():
                y = labels(z, amt)[:, :, :3]
                q = bank[split + "_full" + str(h)].astype(float)
                pred = dict(
                    direct=q[:, :, :3], full=forecasts(q, r), peer=forecasts(q, np.take_along_axis(r, rotate(live), 1))
                )
                if h == 128:
                    for arm in ("wrong", "base"):
                        pred[arm] = forecasts(bank[split + "_" + arm + "128"].astype(float), r)
                for scope, i in scopes(z).items():
                    scores = {k: metrics(p, y, live)[i] for k, p in pred.items()}
                    if scope == "all":
                        print(split, h, scores["full"].mean(0))
                    for key in scores:
                        if key != "full":
                            g.summarize(
                                rows,
                                meta.iloc[i],
                                "mse" + str(h),
                                split,
                                scope,
                                key + "_vs_full",
                                ["hp", "survives", "falls"],
                                scores[key],
                                scores["full"],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "carminitemse.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
