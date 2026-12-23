"""Fornacite. Score one-second incoming firearm injuries.
Every decision gets one vote, shared across eligible living players.
"""

import numpy as np
import pandas as pd
from carminitescore16 import development, g, m, read, scopes, truth
from fornacitenet16 import FILE


def report(path, out, pairs):
    z, _, bank = read(path)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    live = z["live"]
    actor = np.arange(10) == z["u"][:, None]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    y = truth(z)[:, :, 0]
    rows = []
    first = scopes(z)["first"]
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        errors = {
            key.split("_")[1]: (p.astype(float) - y) ** 2 for key, p in bank.items() if key.startswith(split + "_")
        }
        for scope, mask in dict(
            all=live, actor=live & actor, team=live & ally & ~actor, rival=live & ~ally, first=live
        ).items():
            i = first if scope == "first" else np.flatnonzero(mask.any(1))
            scores = {k: ((v * mask).sum(1) / mask.sum(1).clip(min=1))[i, None] for k, v in errors.items()}
            if scope == "all":
                print(split, {k: round(float(v.mean()), 7) for k, v in scores.items()})
            for a, b in pairs:
                if a in scores and b in scores:
                    g.summarize(
                        rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, ["hurt"], scores[a], scores[b]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / (out + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    report(
        FILE,
        "fornacitescore",
        [(k, "full") for k in ("base", "self", "mate", "wrong")]
        + [("full", "move"), ("reverse", "move"), ("base", "self"), ("base", "mate"), ("base", "move")],
    )
