"""Pyromorphite. Recompute team strength over all 32 surviving sets.
Refit the net-casualty price with after-loss changes to resources
and site reach. Hold current HP and gear fixed except on death.
Use only training outcomes for realized changes. Held integration
uses the per-count plug-in approximation from Pyromorphite price.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align
from pyromorphiteprice16 import (
    CODE,
    FILE,
    REF,
    SETS,
    conditions,
    costs,
    development,
    distributions,
    estimate,
    forms,
    g,
    law,
    load,
    m,
    masks,
    objective,
    price,
    read,
    roster,
    targets,
)


def resources(z):
    with np.load(RAYS) as f:
        x = f["pose"][align(f, z)]
    live = z["live"]
    return [
        (v * live).reshape(-1, 2, 5) @ SETS.T
        for v in (x[:, :, 5] / 100, x[:, :, 7] / 4500, x[:, :, 6] / 100, x[:, :, 7] > 2898)
    ]


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    q = resources(z)
    best, total = costs(objective(z, w)[0][:, :, 0])
    idx = targets(z)[-1].reshape(-1, 2, 5) @ CODE
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            ref = estimate(z, cv, x, b - a)
            pred = dict(base=(ref[:, j - i + 5] * mass).sum(1))
            prob = distributions(bank[split], z["live"])
            for name, features in (("resource", q), ("joint", q + [best, total])):
                actual, possible = conditions(z, idx, prob, features, False)
                out = price(z, cv, x, b - a, actual, possible, mass, scale=1)
                pred[name] = out["named"]
                if name == "joint":
                    for k in ("flat", "wrong"):
                        pred[k] = out[k]
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for v, u in [("base", "resource")] + [(k, "joint") for k in ("base", "resource", "flat", "wrong")]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, v + "_vs_" + u, ["win"], loss[v][ix], loss[u][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphitepost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
