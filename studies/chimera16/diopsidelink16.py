"""Diopside. Link a teammate's possible hit to the team injury law.

Use Augite probabilities for which injuries occur and a Flat
two-source forecast for whether a hit on the chosen opponent
includes any helper. Given damage to the threat, hold the helper
fraction constant over injury severity. Keep both marginal
probabilities fixed in the independence comparison. No change
to the marginal win estimate. Development only.
"""

import numpy as np
import pandas as pd
from augiteswing16 import SAVE, context, four, product, selected
from diopsideblend16 import FILE, OLD, OUT, assess_one, development, models, problem, project, read, stats
from diopsideprice16 import RATES
from riebeckiteprice16 import OLD as CROSS


def observe(z, m, s, j, masks):
    src = models(FILE, z, m, s)["flat"].astype(float)
    raw = models(OLD, z, m, s)["split"].astype(float)
    cross = selected(CROSS, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    with np.load(SAVE) as f:
        for k in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[k], z[k][m])
        rates = f[s + "_base_rates"]
    tab, seq, p = context(raw, cross)
    w = (rates * p).sum(1)
    row = np.arange(len(j))
    contact = 1 - raw[:, :, 20]
    linked = np.zeros_like(contact)
    for t in range(5):
        for side in (0, 1):
            v = tab.copy()
            if side == 0:
                v[:, t, 0, :] = 0
                col = seq[:, t] // 5
            else:
                v[:, t, :, 0] = 0
                col = seq[:, t] % 5 + 5
            b = product(v)
            linked[row, col] = (rates * b).sum(1)
            np.testing.assert_allclose(contact[row, col], b.sum(1), atol=1e-6)
    ix = (row[:, None], j)
    rawhelp = project(src, j, masks["all"]).sum(2)
    fraction = rawhelp / src[:, :, :30].sum(2)[ix].clip(1e-12)
    assert fraction.max() < 1.000001
    risk = fraction * contact[ix]
    yes = linked[ix] / contact[ix].clip(1e-10)
    no = (w[:, None] - yes * risk) / (1 - risk).clip(1e-10)
    np.testing.assert_allclose(yes * risk + no * (1 - risk), w[:, None] * np.ones_like(no), atol=1e-7)
    return w, risk, yes, no, rawhelp


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    j, y, _, _, _, _, masks = problem(z, m)
    actual = stats(y)["help"]
    winner = z["win"][m].astype(float)
    rows = []
    with np.load(RATES) as f:
        for key in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[key], z[key][m])
        focus = f["player_focus"]
    for s in ("strict", "teams", "maps"):
        w, p, yes, no, raw = observe(z, m, s, j, masks)
        for tag, i in (("focus", focus), ("killer", masks["killer"].argmax(1)), ("top", p.argmax(1))):
            ix = (np.arange(len(j)), i)
            a = actual[ix]
            keep = np.ones(len(j), bool)
            pred = dict(link=four(p[ix], yes[ix], no[ix]), independent=four(p[ix], w, w), flat=four(raw[ix], w, w))
            assess_one(rows, here, fr, s, keep, tag, "joint", four(a, winner, winner), pred, "link")
            assess_one(rows, here, fr, s, keep, tag, "help", a, dict(link=p[ix], flat=raw[ix]), "link")
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "diopsidelink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
