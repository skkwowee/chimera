"""Stolzite. At fixed casualty counts does it matter who loses armor,
health and equipment? Center player losses on uniform feasible death
sets in training and forecast their conditional mean at evaluation.
Use the Pyromorphite price estimator with a current armor control.
"""

import numpy as np
import pandas as pd
from pyromorphiteprice16 import (
    CODE,
    FILE,
    REF,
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
    price,
    read,
    roster,
    targets,
)
from stolziteprice16 import RAYS, align, features


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    x = features(z, x)["armor"]
    with np.load(RAYS) as f:
        pose = f["pose"][align(f, z)]
    hp, vest, gear = [costs(pose[:, :, j] * z["live"] / scale)[1] for j, scale in ((5, 100), (6, 100), (7, 4500))]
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
            actual, possible = conditions(z, idx, prob, [hp, vest, gear], True)
            pred.update(price(z, cv, x, b - a, actual, possible, mass))
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for v, u in [("base", "named"), ("flat", "named"), ("wrong", "named")]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, v + "_vs_" + u, ["win"], loss[v][ix], loss[u][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "stolzitecost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
