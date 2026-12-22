"""Augite. Which possible gun death changes the round estimate?

Restrict each pair table in turn to the victim's gun death. Apply
the same transition and prices. This yields P(death, win) before
the exchange. Rank living players by predicted variance between
death and no-death branches. Nothing is changed in the replay.
These are conditional associations under the team model, not
the impact of an intervention. Compare four-outcome forecasts
against treating wins and gun deaths as independent. Score the
winner conditional on the observed branch separately as an
offline diagnostic. Development only.
"""

import numpy as np
import pandas as pd
from augitelink16 import (
    FILE,
    OLD,
    OUT,
    assess_one,
    collect,
    context,
    development,
    local,
    models,
    product,
    read,
    selected,
    terms,
    truth,
)
from riebeckiteprice16 import SAVE


def branches(z, m, s):
    raw = models(FILE, z, m, s)["split"].astype(float)
    q = terms(raw[:, :, :31])
    cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    with np.load(SAVE) as f:
        for k in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[k], z[k][m])
        rates = f[s + "_base_rates"]
        prior = f[s + "_base_state"]
    tab, seq, p = context(raw, cross)
    w = (rates * p).sum(1)
    joint = np.zeros_like(q["death"])
    mass = np.zeros_like(joint)
    row = np.arange(len(p))
    for j in range(5):
        for side in (0, 1):
            v = tab.copy()
            if side == 0:
                v[:, j, :3, :] = 0
                col = seq[:, j] // 5
            else:
                v[:, j, :, :3] = 0
                col = seq[:, j] % 5 + 5
            b = product(v)
            joint[row, col] = (rates * b).sum(1)
            mass[row, col] = b.sum(1)
    np.testing.assert_allclose(mass, q["death"], atol=1e-6)
    yes = joint / mass.clip(1e-14)
    no = (w[:, None] - joint) / (1 - mass).clip(1e-14)
    assert yes.max() <= 1.000001 and no.min() > -1e-7 and no.max() <= 1.000001
    yes = np.where(mass > 1e-12, yes, no)
    swing = mass * (1 - mass) * (yes - no) ** 2
    return raw, w, prior, mass, yes, no, swing


def four(p, yes, no):
    return np.stack([p * yes, p * (1 - yes), (1 - p) * no, (1 - p) * (1 - no)], -1)


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    y = z["win"][m].astype(float)
    a = terms(collect(truth(z)[m])[:, :, :31])
    death = a["death"]
    slots = local(z)[m]
    n = len(y)
    row = np.arange(n)
    keep = np.ones(n, bool)
    rows = []
    for s in ("strict", "teams", "maps"):
        raw, w, prior, p, yes, no, swing = branches(z, m, s)
        for tag, col in (
            ("swing", swing.argmax(1)),
            ("risk", p.argmax(1)),
            ("killer", (slots == z["killer"][m, None]).argmax(1)),
        ):
            sel = (row, col)
            g = death[sel]
            assert (p[sel] > 1e-10).all()
            a1 = yes[sel]
            a0 = no[sel]
            prob = p[sel]
            obs = four(g, y, y)
            pred = dict(branch=four(prob, a1, a0), independent=four(prob, w, w), state=four(prob, prior, prior))
            assess_one(rows, here, fr, s, keep, tag, "joint", obs, pred, "branch")
            assess_one(rows, here, fr, s, keep, tag, "both", obs[:, 0], {k: v[:, 0] for k, v in pred.items()}, "branch")
            lookup = np.where(g > 0, a1, a0)
            assess_one(
                rows, here, fr, s, keep, tag, "after", y, dict(branch=lookup, independent=w, state=prior), "branch"
            )
            for val, key in ((1, "death"), (0, "survived")):
                assess_one(rows, here, fr, s, g == val, tag, key, y, dict(branch=lookup, independent=w), "branch")
            print(
                s,
                tag,
                round(float(g.mean()), 4),
                round(float(abs(a1 - a0).mean()), 4),
                round(float(swing[sel].mean()), 6),
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "augiteswing.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
