"""Fornacite. Compare sources of expected survivor damage.
Condition on forecast casualty counts and reuse Carminite prices.
The joint design gives each source a separate training coefficient.
"""

import numpy as np
import pandas as pd
from carminiteprice16 import expected
from carminitescore16 import OLD
from fornaciteall16 import FILE, damage, labels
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
    amounts = damage(z)
    outcomes = {k: labels(z, v)[:, :, 1].reshape(-1, 2, 5).sum(2)[:, :, None] for k, v in amounts.items()}
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f, np.load(OLD) as old:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
            np.testing.assert_array_equal(old[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            sets = old[split][:, :64].reshape(-1, 2, 32).astype(float)
            pred = dict(count=(mass * estimate(z, cv, x, b - a)[:, j - i + 5]).sum(1))
            costs = {}
            for name, y in outcomes.items():
                q = bank[split + "_" + name].astype(float)
                costs[name] = expected(z, sets, q)
                choices = {name: costs[name]}
                if name == "all":
                    choices["sum"] = costs["gun"] + costs["other"]
                pred.update(price(z, cv, x, b - a, y, choices, mass))
            obs = np.concatenate([outcomes[k] for k in ("gun", "other")], 2)
            forecast = np.concatenate([costs[k] for k in ("gun", "other")], 3)
            pred.update(price(z, cv, x, b - a, obs, {"joint": forecast}, mass))
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for k, c in (
                    [("count", k) for k in ("gun", "other", "all", "joint")]
                    + [("gun", k) for k in ("all", "sum", "limit", "joint")]
                    + [("all", "sum"), ("all", "limit")]
                ):
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "fornaciteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
