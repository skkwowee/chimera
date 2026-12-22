"""Mimetite. Matched controls for the compact round price.
Use the original Adamite held casualty mass throughout. Clock includes
five additional timing and planted-state columns. Compare identical
width objective summaries conditioned on the weaker side of the map,
straight-line distance and nav routes. No held plant future is used.
"""

import numpy as np
import pandas as pd
from mimetitebridge16 import REF, development, forms, g, law, load, m, masks, read, roster
from mimetitefinal16 import estimate


def main():
    z, _, bank = read(REF)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    items = {k: arms[k][0] for k in ("full", "linear", "other", "only")}
    items["clock"] = items["full"][:, :5]
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_full"], z) @ code
        loss = {}
        for name, x in items.items():
            p = estimate(z, cv, np.c_[core, x], b - a)
            loss[name] = (((mass * p).sum(1) - z["win"]) ** 2)[:, None]
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for x in ("clock", "only", "other", "linear"):
                g.summarize(
                    rows, meta.iloc[ix], "brier", split, scope, x + "_vs_full", ["win"], loss[x][ix], loss["full"][ix]
                )
    pd.DataFrame(rows).to_csv(m.OUT / "mimetitecontrol.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
