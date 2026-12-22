"""Hedenbergite. Price a recent shooter's duel using information at the pause.

Choose a live actor with recent fire but no recent opposing gun
damage where possible. Break ties by alignment to open probes and
facing. Fallback to the best alignment among all live actors. For
both selected players, compare knowing gun deaths alone, then add
whether the target is hit and whether the actor or teammate gets
there first. Fit on one sampled clock per kill. Integrate held
forecasts, never held outcomes, except in After diagnostics.
Win refers to the side of the initial killer. Development only.
"""

import numpy as np
import pandas as pd
from augitelink16 import OLD, context, selected
from augitereply16 import FILE as PRIOR
from diopsideprice16 import joined
from ferberiteprice16 import CACHE, choose_rows, counts, design, forces, groups, price
from hedenbergitepair16 import FILE, FOE, truth
from hedenbergitescore16 import OUT, assess_one, bank, development, models, problem, read
from riebeckiteprice16 import SAVE

RATES = CACHE / "hedenbergiteprice-duel-local.npz"
FALL = np.arange(10) % 2
KILL = np.isin(np.arange(10) // 2, [2, 4]).astype(int)
ME = np.isin(np.arange(10) // 2, [1, 2]).astype(int)
ALLY = (np.arange(10) >= 6).astype(int)


def choose(z, masks):
    a = bank(z)["base"]

    def block(k):
        return np.concatenate([a[..., k], a[..., k + 26].transpose(0, 2, 1)], 1)

    rank = (block(29) + 0.2 * block(19)).max(2)
    return np.where(masks["live"], rank + 3 * masks["miss"], -1).argmax(1)


def scenarios(z, i, kind):
    _, ally, rival = forces(z)
    us = i[:, None] >= 5
    side = 2.0 * us - 1
    out = counts(ally - us * FALL - (~us) * KILL, rival - (~us) * FALL - us * KILL)
    parts = [out * 3, 4 * side[..., None] * (KILL - FALL)[:, None]]
    if kind == "contact":
        parts.append(3 * side[..., None] * (ME + ALLY)[:, None])
    if kind == "source":
        parts.append(3 * side[..., None] * np.stack([ME, ALLY], 1))
    return np.concatenate(parts, 2)


def baseline(z, m, s):
    cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    q = models(PRIOR, z, m, s)["split"].astype(float)
    with np.load(SAVE) as g:
        for k in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(g[k], z[k][m])
        state = g[s + "_base_state"]
        prior = (context(q, cross)[2] * g[s + "_base_rates"]).sum(1)
    return state, prior


def main():
    z = read()
    d = development()[0]
    m = z["dt"] == 16
    f = d.iloc[z["r"]].reset_index(drop=True)
    fr = f.iloc[m].reset_index(drop=True)
    here = dict(r=z["r"][m])
    ref, _, masks = problem(z, np.ones_like(m))
    i = choose(z, masks)
    row = np.arange(len(i))
    with np.load(FILE) as g:
        np.testing.assert_array_equal(ref[m], g["ref"])
    h = truth(z, ref + FOE, masks["live"])[row, i].sum(1)
    np.testing.assert_allclose(h.sum(1), 1, atol=1e-6)
    test = np.arange(len(fr))
    feature = design(z, d)[0]
    sel = choose_rows(z)
    win = z["win"][m].astype(float)
    rows = []
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    save["focus"] = i[m]
    for s, cv in groups(d, dict(r=z["r"], frame=f)):
        p = {
            k: v[test, i[m]].astype(float).sum(1)
            for k, v in models(FILE, z, m, s).items()
            if k in ("clock", "direct", "flat")
        }
        state, prior = baseline(z, m, s)
        rates = {key: price(z, feature, scenarios(z, i, key), h, sel, cv)[m] for key in ("death", "contact", "source")}
        for key, a in rates.items():
            save[s + "_" + key] = a
        picked = p["clock"]
        scores = {k: (picked * v).sum(1) for k, v in rates.items()}
        scores.update({k: (v * rates["source"]).sum(1) for k, v in p.items() if k != "clock"})
        scores.update(state=state, prior=prior)
        joint = {k: joined(picked, v) for k, v in rates.items()}
        joint["independent"] = joined(picked, scores["source"][:, None])
        joint["prior"] = joined(picked, prior[:, None])
        post = {k: (h[m] * v).sum(1) for k, v in rates.items()}
        post["before"] = scores["source"]
        for tag, keep in (
            ("all", np.ones(len(fr), bool)),
            ("miss", masks["miss"][row, i][m]),
            ("rival", masks["rival"][row, i][m]),
        ):
            for name, b, arm in (
                ("win", win, scores),
                ("joint", joined(h[m], win[:, None]), joint),
                ("after", win, post),
            ):
                assess_one(rows, here, fr, s, keep, tag, name, b, arm, "source")
        print(s, {k: round(float(((v - win) ** 2).mean()), 7) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "hedenbergiteprice.csv", index=False, float_format="%.9f")
    np.savez(RATES, **save)


if __name__ == "__main__":
    main()
