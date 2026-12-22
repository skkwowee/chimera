"""Xylia. Compare forecast losses for three-second impact pricing.

Repeat the Willowfin three-second count price fits exactly. Hold the
value model and blend fixed. Replace Willowfin risk just for the initial
duel, just for the other players, or for everyone. Risk is the union of
a first personal gun death and a gun kill followed by loss. Outcome-based
counts are training labels. Include the frozen two-second benchmark.
"""

import numpy as np
import pandas as pd
from willowfinbridge16 import evaluate, expectation, first, loss, outside, priors, setup
from willowfinbridge16 import read as old
from xyliascore16 import BANK, OUT, SPLITS, read


def main():
    z = setup()
    t = z["t"]
    with np.load(BANK) as f:
        b = dict(f)
    role = b["role"]
    lost = (role < 5) | ((role >= 5) & (role < 10) & (b["fate"] > 0))
    away = outside(t)
    rows = []
    for s in (*SPLITS, "clean"):
        price = priors(z, s, dict(all=lost))["all"]
        with np.load(OUT / f"willowfinvalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["e"], t["e"])
            p = {k: f[k] for k in ("half", "objective")}
        base = loss(old(t, s, "branch"))
        new = loss(read(t, s, "both"))
        risk = dict(
            original=base,
            both=new,
            solo=loss(read(t, s, "solo")),
            direct=loss(read(t, s, "direct")),
            outside=np.where(away, new, base),
            pair=np.where(away, base, new),
        )
        for k, v in risk.items():
            p[k] = 0.5 * (p["objective"] + expectation(v, price))
        r = z["r"]
        ix = np.arange(len(r))
        for name, j in dict(all=ix, first=first(r, t["clock"], -ix), late=ix[z["clock"] >= 90]).items():
            tests = [(k, "both") for k in p if k != "both"] + [("original", "outside"), ("original", "pair")]
            evaluate(
                rows,
                s,
                "impact",
                name,
                z["d"].iloc[r[j]].reset_index(drop=True),
                z["y"][j],
                {k: v[j] for k, v in p.items()},
                tests,
                np.ones(len(j)),
            )
        print(s, *(round(((p[k] - t["won"]) ** 2).mean(), 7) for k in p), flush=True)
    df = pd.DataFrame(rows)
    prev = pd.read_csv(OUT / "willowfinbridge.csv")
    for s in (*SPLITS, "clean"):
        a = prev[(prev.split == s) & (prev.scope == "all") & (prev.model == "full")].score.iloc[0]
        q = df[(df.split == s) & (df.scope == "all") & (df.ref == "original")].base.iloc[0]
        np.testing.assert_allclose(q, a, atol=1.0e-9, rtol=0)
    df.to_csv(OUT / "xyliabridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
