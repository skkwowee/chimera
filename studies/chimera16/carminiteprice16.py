"""Carminite. Price expected injuries among survivors.
Fit actual first-second injuries among two-second survivors only on
training clocks. For each held team casualty count, estimate injury
burden from each slot's conditional injury forecast and chance of
surviving that count. Approximate logistic expectation by plug-in.
"""

import numpy as np
import pandas as pd
from carminitescore16 import FILE, OLD, rotate, truth
from pyromorphiteprice16 import (
    REF,
    SETS,
    collapse,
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


def expected(z, sets, q):
    live = z["live"].reshape(-1, 2, 5)
    amounts = (q.reshape(-1, 2, 5) * live) @ (1 - SETS.T)
    return collapse(sets, amounts)[:, :, :, None]


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    y = truth(z)[:, :, 1].reshape(-1, 2, 5).sum(2)[:, :, None]
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f, np.load(OLD) as old:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
            np.testing.assert_array_equal(old[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f[split + "_none"], z)
            sets = old[split][:, :64].reshape(-1, 2, 32).astype(float)
            q = bank[split + "_full"]
            conditional = q[:, :, 3]
            baseline = estimate(z, cv, x, b - a)
            pred = dict(count=(mass * baseline[:, j - i + 5]).sum(1))
            candidates = dict(
                full=conditional,
                peer=np.take_along_axis(conditional, rotate(z["live"]), 1),
                quiet=bank[split + "_quiet"][:, :, 3],
            )
            choices = {k: expected(z, sets, p) for k, p in candidates.items()}
            choices["direct"] = np.broadcast_to(
                (q[:, :, 1] * z["live"]).reshape(-1, 2, 5).sum(2)[:, :, None, None], choices["full"].shape
            )
            pred.update(price(z, cv, x, b - a, y, choices, mass))
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for k in loss:
                    if k != "full":
                        g.summarize(
                            rows,
                            meta.iloc[ix],
                            "brier",
                            split,
                            scope,
                            k + "_vs_full",
                            ["win"],
                            loss[k][ix],
                            loss["full"][ix],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "carminiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
