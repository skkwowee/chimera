"""Carminite. Equal weight per decision, then per living slot.
Use the same casualty forecast in all feature comparisons.
The rotated-risk control does not change the fitted injury heads.
"""

import numpy as np
import pandas as pd
from carminitehelp16 import FILE
from carminitenet16 import risk, rotate, truth
from mimetitefocus16 import development, g, m, read
from pyromorphitenet16 import FILE as OLD
from seranditescore16 import scopes


def forecasts(q, d):
    live = q[:, :, 3] * (1 - d)
    lost = q[:, :, 4] * d
    return np.stack([live + lost, live, lost], 2)


def metrics(p, y, mask):
    return (((p - y) ** 2) * mask[:, :, None]).sum(1) / mask.sum(1).clip(min=1)[:, None]


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    live = z["live"]
    actor = np.arange(10) == z["u"][:, None]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    y = truth(z)[:, :, :3]
    rows = []
    with np.load(OLD) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            r = risk(f, split, z)
            q = bank[split + "_full"]
            pred = dict(direct=q[:, :, :3], peer=forecasts(q, np.take_along_axis(r, rotate(live), 1)))
            for key, v in bank.items():
                if key.startswith(split + "_"):
                    pred[key.split("_")[1]] = forecasts(v, r)
            for scope, mask in dict(
                all=live, actor=live & actor, team=live & ally & ~actor, rival=live & ~ally, first=live
            ).items():
                i = scopes(z)["first"] if scope == "first" else np.flatnonzero(mask.any(1))
                scores = {k: metrics(v, y, mask)[i] for k, v in pred.items()}
                if scope == "all":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in scores.items()})
                for key in scores:
                    if key != "full":
                        g.summarize(
                            rows,
                            meta.iloc[i],
                            "brier",
                            split,
                            scope,
                            key + "_vs_full",
                            ["hurt", "survives", "falls"],
                            scores[key],
                            scores["full"],
                        )
                if "cover" in pred:
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "brier",
                        split,
                        scope,
                        "base_vs_cover",
                        ["hurt", "survives", "falls"],
                        scores["base"],
                        scores["cover"],
                    )
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    "base_vs_shared",
                    ["hurt", "survives", "falls"],
                    scores["base"],
                    scores["shared"],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "carminitepair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
