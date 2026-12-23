"""Direct and conditional win heads versus a structured two-second roster.
Only supervised heads enter comparisons. Separate the Brier for margin
from the round winner. Shuffled margin is a training control only.
"""

import numpy as np
import pandas as pd
from crocoiteaidjoint16 import FILE
from crocoiteaidscore16 import base, data, g, groups, m, price, truth


def main():
    d, z, bank = data()
    core = base(z)
    _, margin, _, _ = truth(z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    units = groups(z)
    rows = []
    with np.load(FILE) as other:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[key], other[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, direct = price(core, win, margin, cv)
            graph = bank[split + "_full"][:, 10:21]
            joint = other[split + "_joint"]
            plain = other[split + "_plain"]
            p = dict(
                logistic=direct,
                roster=(graph * cost).sum(1),
                net=other[split + "_direct"][:, 0],
                joint=joint[:, 0],
                linked=joint[:, 1],
                external=(joint[:, 2:] * cost).sum(1),
                plain=plain[:, 0],
                simple=plain[:, 1],
            )
            if split == "strict":
                p["shuffled"] = other[split + "_shuffle"][:, 0]
            p["ensemble"] = (p["roster"] + p["joint"]) / 2
            for label, values, target, ref in [
                ("win", p, win, "roster"),
                (
                    "margin",
                    dict(roster=graph, joint=joint[:, 2:], plain=plain[:, 2:]),
                    np.eye(11)[5 + margin],
                    "roster",
                ),
            ]:
                err = {name: ((v - target) ** 2).reshape(len(win), -1).sum(1)[:, None] for name, v in values.items()}
                for scope, (r, reduce) in units.items():
                    score = {name: reduce(v) for name, v in err.items()}
                    pairs = [(k, ref) for k in values if k != ref]
                    if label == "win":
                        pairs.extend(
                            [("net", "joint"), ("joint", "linked"), ("plain", "joint"), ("linked", "external")]
                        )
                        if split == "strict":
                            pairs.append(("shuffled", "joint"))
                    for a, b in pairs:
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "brier",
                            split,
                            scope,
                            a + "_vs_" + b,
                            [label],
                            score[a],
                            score[b],
                        )
                    if scope == "round":
                        print(split, label, {k: round(v.mean(), 6) for k, v in score.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaidtest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
