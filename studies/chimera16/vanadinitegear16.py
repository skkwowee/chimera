"""Vanadinite. Does relative equipment strength travel to all misses?
Add the signed log of team equipment value ratios to the existing
net price. Compare a direct logit, a ratio of average living player
values, and a log ratio of total HP. Use four-seed casualty probabilities.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import FILE, development, direct, estimate, forms, g, law, load, m, masks, read, roster


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    ours, hp, e, theirs, ohp, f = z["core"][:, 4:].T
    ratio = np.log((e + 0.05) / (f + 0.05))
    avg = np.log((e / ours + 0.05) / (f / theirs + 0.05))
    health = np.log((hp + 0.25) / (ohp + 0.25))
    arms = dict(
        base=x, ratio=np.c_[x, ratio], average=np.c_[x, avg], health=np.c_[x, health], both=np.c_[x, ratio, health]
    )
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_none"], z) @ code
        loss = {}
        for name, v in arms.items():
            p = estimate(z, cv, v, b - a)
            loss[name] = (((mass * p).sum(1) - z["win"]) ** 2)[:, None]
        loss["direct"] = ((direct(z, cv, arms["both"]) - z["win"]) ** 2)[:, None]
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for first, second in (
                ("base", "ratio"),
                ("base", "health"),
                ("base", "both"),
                ("average", "ratio"),
                ("ratio", "both"),
                ("direct", "both"),
            ):
                g.summarize(
                    rows,
                    meta.iloc[ix],
                    "brier",
                    split,
                    scope,
                    first + "_vs_" + second,
                    ["win"],
                    loss[first][ix],
                    loss[second][ix],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "vanadinitegear.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
