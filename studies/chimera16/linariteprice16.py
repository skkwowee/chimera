"""Linarite. Compare reply-specific follow-up forecasts.
Serandite Joint uses only the victim for the opening branch.
Resource pricing and the focal direct win blend are held fixed.
"""

import numpy as np
import pandas as pd
from linaritefield16 import FILE, targets
from roselitefield16 import FILE as REF
from seranditelong16 import FILE as PRIOR
from seranditescore16 import development, estimate, g, m, read, scopes, sequence


def main():
    z, net, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    _, _, trade, *_, dead = targets(z)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    both = dead[:, :5].any(1) & dead[:, 5:].any(1)
    with np.load(PRIOR) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(z[k], f[k])
        prior = {k: f[k] for k in f.files if k.endswith("_joint")}
    with np.load(REF) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(z[k], f[k])
        for key in f.files:
            if key.endswith("_split"):
                arms[key.replace("_split", "_prior")] = f[key]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost = estimate(z, cv, delta)
        direct = net[split + "_real"]
        scores = {}
        names = ["death", "balance", "both", "win", "blend", "trade"]
        for name in ("victim", "prior", "split", "branch", "exclude"):
            if name == "victim":
                p, mass, two, _ = sequence(prior[split + "_joint"], ally)
                reply = np.zeros(len(p))
            else:
                v = arms[split + "_" + name].astype(float)
                p, mass, two, reply = v[:, :10], v[:, 10:21].copy(), v[:, 21], v[:, 22]
                ct = z["u"] >= 5
                mass[ct] = mass[ct, ::-1]
                np.testing.assert_allclose(mass @ np.arange(-5, 6), (p * (1 - 2 * ally.astype(int))).sum(1), atol=2e-6)
            win = (mass * cost).sum(1)
            scores[name] = np.c_[
                ((p - dead) ** 2).sum(1) / z["live"].sum(1),
                ((mass - np.eye(11)[5 + delta]) ** 2).sum(1),
                (two - both) ** 2,
                (win - z["win"]) ** 2,
                ((win + direct) / 2 - z["win"]) ** 2,
                (trade - reply) ** 2,
            ]
        for scope, i in scopes(z).items():
            for a, b in [
                ("victim", "exclude"),
                ("prior", "exclude"),
                ("split", "branch"),
                ("split", "exclude"),
                ("branch", "exclude"),
            ]:
                n = 5 if a == "victim" else 6
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    a + "_vs_" + b,
                    names[:n],
                    scores[a][i, :n],
                    scores[b][i, :n],
                )
        print(split, {k: v.mean(0)[:5].round(6).tolist() for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "linariteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
