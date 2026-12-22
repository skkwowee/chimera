"""Erythrite. Score history ablations on counts, equal losses and win."""

import numpy as np
import pandas as pd
from erythritemotion16 import FILE
from erythriteprice16 import development, g, groups, law, m, read, roster
from linaritecost16 import fit


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core, us, them, a, b = roster(z)
    x, y = np.indices((6, 6)).reshape(2, -1)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        scores = {}
        for name in ("blind", "still", "remaining", "move", "wrong", "reverse"):
            key = split + "_" + name
            if key not in arms:
                continue
            mass = law(arms[key], z)
            margin = mass @ np.eye(11)[y - x + 5]
            p = fit(z, cv, b - a, core, margin, np.ones((len(a), 1)))
            scores[name] = np.c_[
                ((mass - np.eye(36)[6 * a + b]) ** 2).sum(1),
                ((margin - np.eye(11)[5 + b - a]) ** 2).sum(1),
                (mass[:, 7] - ((a == 1) & (b == 1))) ** 2,
                (p - z["win"]) ** 2,
            ]
        for scope, i in groups(z, us, them).items():
            for name in scores:
                if name == "remaining":
                    continue
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    name + "_vs_remaining",
                    ["counts", "margin", "one_each", "win"],
                    scores[name][i],
                    scores["remaining"][i],
                )
        print(split, {k: v.mean(0).round(7).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "erythritecontrol.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
