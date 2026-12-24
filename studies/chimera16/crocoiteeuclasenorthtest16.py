"""Matched direct, route, carrier and objective-pricing comparisons."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import OUT, losses, score, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclasenorthnet16 import SPLITS, panel, store
from crocoiteeuclasenorthreplace16 import merit


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    g = units(dict(r=ids), r, dict(all=keep))
    with np.load(store("nav")) as a:
        late = a["t"] - a["start"] >= 90 * 64
    with np.load(store("bomb")) as a:
        known = a["carrier"] >= 0
    sub = units(dict(r=ids), r, dict(late=keep & late, early=keep & ~late, held=keep & known))
    y = b["win"][q]
    truth = plant <= 768
    rows = []
    with (
        np.load(store("clock")) as net,
        np.load(store("net")) as old,
        np.load(merit("factor")) as a,
        np.load(knell("price")) as price,
    ):
        for split in SPLITS:
            k = split + "_"
            integral = (price[k + "joint"][q] * a[k + "full_law"]).sum(1)
            win0, p0 = old[k + "base"][:, :2].T
            vals = {
                "base": np.c_[(p0 - truth) ** 2, losses(y, win0), (win0 - y) ** 2, (win0 - y) ** 2, (integral - y) ** 2]
            }
            for key in net:
                if not key.startswith(k):
                    continue
                name = key[len(k) :]
                direct, p, u, v = net[key].T
                pred = u + p * (v - u)
                fixed = u + p0 * (v - u)
                moved = (integral + (p - p0) * (v - u)).clip(0, 1)
                vals[name] = np.c_[
                    (p - truth) ** 2, losses(y, direct), (pred - y) ** 2, (fixed - y) ** 2, (moved - y) ** 2
                ]
            labels = ["plant", "win", "log", "mixture", "fixed", "moved"]
            for ref in ("base", "site", "carry"):
                score(rows, d, g, split, "clock", vals, labels, ref)
            score(
                rows,
                d,
                sub,
                split,
                "subset",
                {k: vals[k] for k in ("base", "carry", "risk", "wrong", "line")},
                labels,
                "carry",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenorthtest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
