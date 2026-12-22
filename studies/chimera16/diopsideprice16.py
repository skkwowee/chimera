"""Diopside. Does the order of help and death change the round odds?

Use one focal player per reading. Focus chooses the most exposed
player from both teams, using their threat's aim and current probe.
Killer uses the initiating killer regardless of danger. Determine
both occupants at the pause. Price five outcomes with a fold-local
logistic round model on one sampled clock per kill. Death ignores
help, Help adds any helper hit, Order distinguishes help while the
player survives, before death and at or after death. Retain the
same state model and logistic penalty. Integrate the held tactical
distributions without using held outcomes. After is a separate
diagnostic with the observed branch revealed. Development only.
"""

import numpy as np
import pandas as pd
from augitelink16 import OLD, context, selected
from augitereply16 import FILE as PRIOR
from diopsidescore16 import FILE, OUT, assess_one, bank, development, models, problem, read, stats
from ferberiteprice16 import CACHE, choose_rows, counts, design, forces, groups, price
from riebeckiteprice16 import SAVE

RATES = CACHE / "diopsideprice-branch-local.npz"
FALL = np.array([0, 1, 1, 1, 0])
HELP = np.array([1, 1, 1, 0, 0])


def choose_focus(z, b, j, masks):
    def incoming(i):
        v = b["base"]
        a = np.concatenate([v[..., i + 26], v[..., i].transpose(0, 2, 1)], 1)
        return a[np.arange(len(j))[:, None], np.arange(10), j % 5]

    rank = 3 * masks["edge"] + incoming(29) + 0.2 * incoming(19)
    focus = np.where(masks["all"], rank, -1).argmax(1)
    return dict(focus=focus, killer=masks["killer"].argmax(1))


def scenarios(z, i, kind):
    _, ally, rival = forces(z)
    us = i[:, None] >= 5
    side = 2.0 * us - 1
    out = counts(ally - us * FALL, rival - (~us) * FALL)
    parts = [out * 3, -4 * side[..., None] * FALL[:, None]]
    if kind == "help":
        parts.append(3 * side[..., None] * HELP[:, None])
    if kind == "order":
        parts.append(3 * side[..., None] * np.eye(5)[:, :3])
    return np.concatenate(parts, 2)


def joined(p, r):
    return np.concatenate([p * r, p * (1 - r)], 1)


def main():
    z = read()
    d = development()[0]
    m = z["dt"] == 16
    f = d.iloc[z["r"]].reset_index(drop=True)
    fr = f.iloc[m].reset_index(drop=True)
    here = dict(r=z["r"][m])
    keep = np.ones(len(fr), bool)
    take = np.ones(len(m), bool)
    j, y, _, _, _, _, masks = problem(z, take)
    focus = choose_focus(z, bank(z), j, masks)
    actual = stats(y)["order"]
    row = np.arange(len(j))
    test = np.arange(len(fr))
    feature = design(z, d)[0]
    sel = choose_rows(z)
    win = z["win"][m].astype(float)
    rows = []
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    for tag, i in focus.items():
        save["player_" + tag] = i[m]
    for s, cv in groups(d, dict(r=z["r"], frame=f)):
        raw = models(FILE, z, m, s)
        p = {k: stats(v.astype(float))["order"] for k, v in raw.items() if k in ("clock", "direct", "independent")}
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        q = models(PRIOR, z, m, s)["split"].astype(float)
        with np.load(SAVE) as g:
            for k in ("r", "tick", "killer", "dt"):
                np.testing.assert_array_equal(g[k], save[k])
            state = g[s + "_base_state"]
            prior = (context(q, cross)[2] * g[s + "_base_rates"]).sum(1)
        for tag, i in focus.items():
            h = actual[row, i]
            np.testing.assert_allclose(h.sum(1), 1, atol=1e-6)
            rates = {key: price(z, feature, scenarios(z, i, key), h, sel, cv)[m] for key in ("death", "help", "order")}
            prob = {k: v[test, i[m]] for k, v in p.items()}
            for key, a in rates.items():
                save[s + "_" + tag + "_" + key] = a
            picked = prob["direct"]
            scores = {k: (picked * v).sum(1) for k, v in rates.items()}
            scores.update({k: (v * rates["order"]).sum(1) for k, v in prob.items() if k != "direct"})
            scores.update(state=state, prior=prior)
            joint = {k: joined(picked, v) for k, v in rates.items()}
            joint["independent"] = joined(picked, scores["order"][:, None])
            joint["prior"] = joined(picked, prior[:, None])
            post = {k: (h[m] * v).sum(1) for k, v in rates.items()}
            post["before"] = scores["order"]
            for name, b, arm in (
                ("win", win, scores),
                ("joint", joined(h[m], win[:, None]), joint),
                ("after", win, post),
            ):
                assess_one(rows, here, fr, s, keep, tag, name, b, arm, "order")
            print(s, tag, {k: round(float(((v - win) ** 2).mean()), 7) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "diopsideprice.csv", index=False, float_format="%.9f")
    np.savez(RATES, **save)


if __name__ == "__main__":
    main()
