"""Erythrite. Compare horizons at the same reading.
The first half of each comparison uses the two-second estimate.
Integrate over the full count table using a linear casualty coefficient
on the logit scale. Use only training outcomes to price a casualty.
The direct logistic forecast omits the future margin in training.
"""

import numpy as np
import pandas as pd
from erythriteprice16 import FILE as TWO
from erythriteprice16 import development, g, groups, law, m, read, roster
from erythritespan16 import FILE, window
from linaritecost16 import fit


def bank(z):
    with np.load(FILE) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(z[k], f[k])
        arms = dict(f)
    with np.load(TWO) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(z[k], f[k])
        arms.update({k.replace("_split", "_128"): f[k] for k in f.files if k.endswith("_split")})
    return arms


def margins(z, v):
    a, b = np.indices((6, 6)).reshape(2, -1)
    return law(v, z) @ np.eye(11)[b - a + 5]


def main():
    z, _, _ = read(TWO)
    arms = bank(z)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core, us, them, _, _ = roster(z)
    side = 1 - 2 * (np.arange(10) // 5 == z["u"][:, None] // 5).astype(int)
    horizons = (64, 128, 192, 256, 384)
    delta = {h: (window(z, h)[2] * side).sum(1) for h in horizons}
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = {}
        for h in horizons:
            mass = margins(z, arms[split + "_" + str(h)])
            pred[str(h)] = fit(z, cv, delta[h], core, mass, np.ones((len(z["r"]), 1)))
        pred["mean"] = np.mean(list(pred.values()), 0)
        pred["direct"] = fit(z, cv, delta[128], core, mass, np.zeros((len(mass), 1)))
        scores = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        for scope, i in groups(z, us, them).items():
            for name in scores:
                if name == "128":
                    continue
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "win",
                    split,
                    scope,
                    "128_vs_" + name,
                    ["brier"],
                    scores["128"][i],
                    scores[name][i],
                )
        print(split, {k: v.mean().round(7) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "erythritescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
