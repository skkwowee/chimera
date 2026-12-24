"""Require all living attackers outside either rough site, using only current poses."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import OUT, score, units
from crocoiteeuclasenorthnet16 import SPLITS, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    with np.load(store("nav")) as a:
        dist = np.where(a["live"][:, :5, None], a["dist"][:, 1, :5, :, 0], np.inf).min((1, 2))
        fresh = a["age"] <= 32
    with np.load(store("bomb")) as a:
        held = a["carrier"] >= 0
    masks = dict(
        outside=keep & (dist > 350), recent=keep & (dist > 350) & fresh, near=keep & (dist <= 350), known=keep & held
    )
    g = units(dict(r=ids), r, masks)
    target = plant <= 768
    print({k: (int(m.sum()), int(target[m].sum())) for k, m in masks.items()})
    rows = []
    with np.load(store("clock")) as net, np.load(store("net")) as old:
        for split in SPLITS:
            k = split + "_"
            vals = {
                tag: ((net[k + tag][:, 1] - target) ** 2)[:, None]
                for tag in ("site", "carry", "wrong", "guard", "line")
            }
            vals["base"] = ((old[k + "base"][:, 1] - target) ** 2)[:, None]
            score(rows, d, g, split, "distance", vals, ["plant"], "carry")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenorthoutside.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
