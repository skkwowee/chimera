"""Pyromorphite. Separate opening identity, reply, counts and win.
Two seeds matched across all refits. A predicted trade requires a
valid opening and a later reply. Use all readings for trade scores.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import development, estimate, forms, g, law, load, m, masks, read, roster
from pyromorphiteloss16 import FILE, targets


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    compact = np.c_[core, forms(z, w, core)["only"][0]]
    opener, reply, trade, *_ = targets(z)
    who = np.where(opener > 0, 1 + (opener - 1) // 5, 0)
    i, j = np.indices((6, 6)).reshape(2, -1)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        price = estimate(z, cv, compact, b - a)[:, j - i + 5]
        scores = {}
        for key, v in bank.items():
            if not key.startswith(split + "_"):
                continue
            mass = law(v[:, :36], z)
            win = (mass * price).sum(1)
            first = np.c_[v[:, 0], v[:, 36:46]]
            np.testing.assert_allclose(first.sum(1), 1, atol=2e-6)
            scores[key.split("_")[1]] = np.c_[
                ((first - np.eye(11)[who]) ** 2).sum(1),
                (v[:, -1] - trade) ** 2,
                ((mass - np.eye(36)[6 * a + b]) ** 2).sum(1),
                (win - z["win"]) ** 2,
            ]
        print(split, {k: x.mean(0).round(7).tolist() for k, x in scores.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for name in scores:
                if name == "base":
                    continue
                g.summarize(
                    rows,
                    meta.iloc[ix],
                    "brier",
                    split,
                    scope,
                    "base_vs_" + name,
                    ["first", "trade", "counts", "win"],
                    scores["base"][ix],
                    scores[name][ix],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphitecredit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
