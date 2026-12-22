"""Schefferite. Paired development scores for estimated sight.

Link the marginal one-second kill and death probabilities under
independence with the armor-aware roster prices from Johannsenite.
Compare an equal blend of Track's tactical price with a direct model
(two seeds each) to a direct four-seed ensemble. First uses one clock
per round. Conditional subsets use inputs only. Intervals resample
series with fixed predictions. No selection adjustment.
"""

import numpy as np
import pandas as pd
from johannsenitenet16 import development, e, g, m
from johannsenitescore16 import losses, price
from schefferitenet16 import FILE


def link(v, law):
    a, b = (1 - v[:, [14, 21]].astype(float)).T
    return (law * np.c_[(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]).sum(1)


def scopes(z):
    first = e.first_crossing(z, np.ones(len(z["r"])), 0)
    return dict(
        all=np.arange(len(z["r"])),
        first=first,
        after=np.flatnonzero(z["first"]),
        fog=np.where((z["wall"][:, :, :2] != z["smoke"][:, :, :2]).any((1, 2)))[0],
        flash=np.where((z["smoke"][:, :, :2] != z["view"][:, :, :2]).any((1, 2)))[0],
        new=np.where(z["valid"] & ((z["view"][:, :, 1] > 0) & (z["prior"][:, :, 1] == 0)).any(1))[0],
    )


def main():
    with np.load(FILE) as f:
        z = dict(f)
    d = development()[0]
    r = z["r"]
    meta = d.iloc[r].reset_index(drop=True)
    rows = []
    keys = ["give", "take", "kill", "death", "target", "source", "victim", "killer", "joint_win", "linked"]
    rich = dict(z, core=np.c_[z["core"], z["margin"]])
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        linear, law = price(rich, cv)
        arms = {k.split("_")[1]: p for k, p in z.items() if k.startswith(split + "_")}
        loss = {k: losses(z, v, law) for k, v in arms.items() if v.ndim == 2}
        win = {k: v.astype(float) for k, v in arms.items() if v.ndim == 1}
        win.update(linear=linear, linked=link(arms["track"], law))
        win["ensemble"] = (win["real"] + win["replicate"]) / 2
        win["blend"] = (win["real"] + win["linked"]) / 2
        err = {k: ((v - z["win"]) ** 2)[:, None] for k, v in win.items()}
        for scope, i in scopes(z).items():
            print(split, scope, len(i), flush=True)
            for a, b in (
                ("base", "wall"),
                ("wall", "smoke"),
                ("smoke", "screen"),
                ("base", "screen"),
                ("screen", "track"),
                ("base", "track"),
                ("wrong", "track"),
                ("stale", "track"),
            ):
                if (
                    a not in loss
                    or b not in loss
                    or (scope in ("fog", "flash", "new") and a not in ("wall", "smoke", "base", "screen"))
                ):
                    continue
                g.summarize(rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, keys, loss[a][i], loss[b][i])
            if scope in ("all", "after", "first"):
                for a, b in (
                    ("plain", "real"),
                    ("linear", "linked"),
                    ("real", "linked"),
                    ("real", "ensemble"),
                    ("real", "blend"),
                    ("ensemble", "blend"),
                ):
                    g.summarize(
                        rows, meta.iloc[i], "round", split, scope, a + "_vs_" + b, ["win"], err[a][i], err[b][i]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "schefferitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
