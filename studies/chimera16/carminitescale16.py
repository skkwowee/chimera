"""Carminite. Is the same injury more expensive on a short roster?
Divide incoming damage among survivors by start or projected count
to the specified power. Preserve actor sign and predicted mass.
"""

import numpy as np
import pandas as pd
from carminitehp16 import FILE, damage, labels
from carminiteprice16 import expected
from carminitescore16 import OLD
from pyromorphiteprice16 import (
    REF,
    development,
    estimate,
    forms,
    g,
    law,
    load,
    m,
    masks,
    price,
    read,
    roster,
)


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    survive = z["live"] & (z["die"] > 128)
    y = labels(z, damage(z)[128])[:, :, 1].reshape(-1, 2, 5).sum(2)[:, :, None]
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f, np.load(OLD) as old:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
            np.testing.assert_array_equal(old[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            sets = old[split][:, :64].reshape(-1, 2, 32).astype(float)
            q = bank[split + "_full128"].astype(float)
            conditional = q[:, :, 3]
            baseline = estimate(z, cv, x, b - a)
            pred = dict(count=(mass * baseline[:, j - i + 5]).sum(1))
            burden = expected(z, sets, conditional)
            after = survive.reshape(-1, 2, 5).sum(2).clip(min=1)
            before = z["live"].reshape(-1, 2, 5).sum(2)
            count = (before[:, :, None] - np.arange(6)).clip(min=1)
            for name, power in (("full", 0), ("sqrt", 0.5), ("mean", 1), ("start", 1)):
                n = before if name == "start" else after
                denom = before[:, :, None] if name == "start" else count
                value = y / (n[:, :, None] / 3) ** power
                choices = {name: burden / (denom[:, :, :, None] / 3) ** power}
                pred.update(price(z, cv, x, b - a, value, choices, mass))
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for k, c in [
                    ("count", "full"),
                    ("count", "mean"),
                    ("full", "sqrt"),
                    ("full", "mean"),
                    ("full", "start"),
                    ("start", "mean"),
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "carminitescale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
