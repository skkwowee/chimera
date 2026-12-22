"""Mimetite. Final exploratory ablation after compact route controls.
Keep Adamite clock inputs, remove the five added clock features,
and use four-seed casualty laws versus resource and direct prices.
Compare with a matched straight-distance model. All development only.
"""

import numpy as np
import pandas as pd
from mimetitebridge16 import development, forms, g, law, load, m, masks, read, roster
from mimetitefinal16 import estimate
from mimetiteprice16 import direct
from mimetiteseed16 import FILE


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    compact = np.c_[core, arms["only"][0]]
    linear = np.c_[core, arms["linear"][0][:, 5:]]
    assert compact.shape == linear.shape
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        old = estimate(z, cv, core, b - a)
        route = estimate(z, cv, compact, b - a)
        line = estimate(z, cv, linear, b - a)
        mass = law(bank[split + "_none"], z) @ code
        before = law(bank[split + "_base"], z) @ code
        pred = dict(
            direct=direct(z, cv, compact),
            base=(old * before).sum(1),
            current=(old * mass).sum(1),
            context=(route * before).sum(1),
            joint=(route * mass).sum(1),
            linear=(line * mass).sum(1),
        )
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for x in ("base", "current", "context", "linear", "direct"):
                g.summarize(
                    rows, meta.iloc[ix], "brier", split, scope, x + "_vs_joint", ["win"], loss[x][ix], loss["joint"][ix]
                )
    pd.DataFrame(rows).to_csv(m.OUT / "mimetitefocus.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
