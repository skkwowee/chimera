"""Carminite. Does predicted damage add after controlling armor?
Compare smoothed log armor and its raw team imbalance. Keep the
same expected survivor damage and the same casualty predictions.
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
from stolziteprice16 import RAYS, align, features


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    vest = features(z, x)["armor"]
    with np.load(RAYS) as data:
        armor = data["pose"][align(data, z), :, 6] * z["live"] / 100
    diff = (armor[:, :5].sum(1) - armor[:, 5:].sum(1)) * np.where(z["u"] < 5, 1.0, -1.0)
    raw = np.c_[x, diff]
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
            burden = expected(z, sets, conditional)
            pred = {}
            for name, design in (("base", x), ("armor", vest), ("raw", raw)):
                baseline = estimate(z, cv, design, b - a)
                pred[name] = (mass * baseline[:, j - i + 5]).sum(1)
                pred.update(price(z, cv, design, b - a, y, {name + "hp": burden}, mass))
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for k, c in [
                    ("base", "armorhp"),
                    ("base", "rawhp"),
                    ("armor", "armorhp"),
                    ("raw", "rawhp"),
                    ("basehp", "armorhp"),
                    ("basehp", "rawhp"),
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "carminitevest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
