"""Carminite. Does the gain require any injury forecast?
Compare a zero adjustment, fold-specific training mean per survivor,
side mean, direct injury burden and slot-specific conditional means.
All share the same train-only damage price and count distribution.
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
            norm = np.zeros_like(conditional)
            for tr, te in zip(*cv, strict=True):
                norm[te] = y[tr].sum() / survive[tr].sum()
            live = z["live"].reshape(-1, 2, 5)
            pool = (conditional.reshape(-1, 2, 5) * live).sum(2) / live.sum(2).clip(min=1)
            side = np.repeat(pool, 5, axis=1)
            avg = np.broadcast_to(
                (conditional * z["live"]).sum(1, keepdims=True) / z["live"].sum(1, keepdims=True), conditional.shape
            )
            candidates = dict(full=conditional, constant=norm, team=side, same=avg, zero=norm * 0)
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
    pd.DataFrame(rows).to_csv(m.OUT / "carminitenull.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
