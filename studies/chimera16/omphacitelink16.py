"""Omphacite. Does the round model still need screen information
when integrating probable injury states?

Compare direct fits to predicted-branch averages on the same
development pauses. Decompose using Augite versus Focus for the
injury model. Use one price fit per split in both. For equal
counts, require at least one sight probe on each team. Advantage
requires more players on one side with a ready gun and a probe
within five degrees. All pressure information is spectator-only.
"""

import numpy as np
import pandas as pd
from omphaciteprice16 import FILE, MAIN, TEST
from omphacitescore16 import OUT, assess_one, bank, development, forecasts, joint, loadkit, models, read, signals


def sample(z, m):
    s = signals(z, bank(z), loadkit(z), "focus")

    def totals(v):
        return v[m].any(2).reshape(m.sum(), 2, 5).sum(2)

    seen = totals(s["screen"])
    tight = totals(s["ready"] & s["near"])
    both = (seen > 0).all(1)
    equal = (seen[:, 0] == seen[:, 1]) & both
    return dict(
        live=np.ones(m.sum(), bool),
        either=seen.sum(1) > 0,
        both=both,
        even=equal,
        more=equal & (tight[:, 1] > tight[:, 0]),
        less=equal & (tight[:, 1] < tight[:, 0]),
        same=equal & (tight[:, 1] == tight[:, 0]),
        asym=equal & (tight[:, 1] != tight[:, 0]),
    )


def predict(z, m, s):
    p = models(FILE, z, m, s)
    paths = joint(z, m, s, {k: v for k, v in forecasts(z, m, s).items() if k in ("augite", "focus")})
    out = {}
    for k in MAIN + (TEST if s == "strict" else ()):
        out["direct_" + k] = p[k + "_state"]
        for mode in paths:
            out[mode + "_" + k] = (paths[mode] * p[k + "_rates"]).sum(1)
    return out


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    masks = sample(z, m)
    win = z["win"][m].astype(float)
    rows = []
    for s in ("strict", "teams", "maps"):
        p = predict(z, m, s)
        for tag, h in masks.items():
            clean = p if tag == "live" else {k: v for k, v in p.items() if k.endswith(("_center", "_base", "_contact"))}
            for test in ("direct_center", "focus_center", "augite_base"):
                if tag not in ("live", "either") and test == "augite_base":
                    continue
                assess_one(rows, here, fr, s, h, tag, "win", win, clean, test)
        print(s, {k: round(((v - win) ** 2).mean().item(), 7) for k, v in p.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "omphacitelink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
