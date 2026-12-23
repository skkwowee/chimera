"""Compare team summaries with player embeddings at fixed clocks."""

import numpy as np
import pandas as pd
from crocoiteforklong16 import FILE as LONG
from crocoiteforknet16 import FILE as SHORT
from crocoiteforkscore16 import OUT, clocks, context, decode, development, forecasts, g, integrate, sample, score
from crocoiteforkset16 import FILE


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(SHORT) as b, np.load(LONG) as l, np.load(FILE) as f:
        s, path = f["s"], f["path"]
        np.testing.assert_array_equal(s, b["s"])
        for k in ("s", "path", "first", "lag", "nxt"):
            np.testing.assert_array_equal(f[k], l[k])
        plan = clocks(z, s)
        _, pressure, sign = context(z, d, 0, s)
        win = d.win.to_numpy()[z["r"][s]].astype(float)
        margin = np.array([0, 1, -1, 2, 0, 0, -2, 0])
        step = np.array([0, 1, -1, 1, 1, -1, -1, 0])
        row = np.arange(len(s))[:, None]
        y = np.eye(8)[path]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            short = forecasts(b, split)["full"]
            long = forecasts(l, split)["full"]
            pred = {k[len(split) + 1 :]: decode(f[k].astype(float)) for k in f.files if k.startswith(split + "_")}
            pred.update(long=long, blend=(pred["full"] + long) / 2, flat=f[split + "_full"][:, 18:26])
            score(
                rows,
                d,
                plan,
                split,
                "path",
                {k: np.c_[((v - y) ** 2).sum(1), (v[:, 3:7].sum(1) - y[:, 3:7].sum(1)) ** 2] for k, v in pred.items()},
                ["sum", "two"],
                "full",
            )
            direct, table = integrate(pressure, win, cv, 5 + sign * margin[path], 11)
            _, prior = integrate(pressure, win, cv, 5 + sign * margin[b["path"]], 11)
            _, one = integrate(pressure, win, cv, (1 + sign * step[path]).astype(int), 3)
            key = (5 + sign[:, None] * margin).astype(int)
            odds = {k: (table[row, key] * v).sum(1) for k, v in pred.items()}
            odds["direct"] = direct
            odds["short"] = (prior[row, key] * short).sum(1)
            odds["first"] = (one[row, (1 + sign[:, None] * step).astype(int)] * pred["full"]).sum(1)
            score(
                rows, d, plan, split, "price", {k: ((v - win) ** 2)[:, None] for k, v in odds.items()}, ["win"], "full"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteforkpool.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
