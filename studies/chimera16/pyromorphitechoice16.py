"""Pyromorphite. Transfer the post-kill cover features to every miss.
Hold the existing casualty forecast and training price structure.
Use T focus or the better team margin across sites, suppressing
alternate-site choice after plant. Reach exponent follows Mimetite.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import FILE, development, estimate, forms, g, law, load, m, masks, read, roster
from mimetiteprice16 import objective


def choice(z, w, linear):
    a = objective(z, w, linear)[0]
    a[w["post"], :, 1] = a[w["post"], :, 0]
    t, c = a[:, :5], a[:, 5:]
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    best = (t.sum(1) - c.sum(1)).max(1)
    front = (t.max(1) - c.max(1)).max(1)
    side = [v for q in (t, c) for v in (q.max(2).sum(1), q.max((1, 2)), q.sum(1).min(1))]
    return sign[:, None] * np.column_stack([best, front, *side])


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    route = choice(z, w, 0)
    arms = dict(base=x, best=np.c_[x, route[:, :2]], all=np.c_[x, route], straight=np.c_[x, choice(z, w, 1)])
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_none"], z) @ code
        loss = {}
        for name, v in arms.items():
            p = estimate(z, cv, v, b - a)
            loss[name] = (((mass * p).sum(1) - z["win"]) ** 2)[:, None]
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for first, second in (("base", "best"), ("base", "all"), ("best", "all"), ("straight", "all")):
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
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphitechoice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
