"""Enstatite. Does losing a player without doing damage change the win estimate?

Retain Augite's 36 probabilities of team injuries. Expand each team
state with a gun death by a flag that at least one such victim did
no opposing gun damage during this window. Apply held Exchange
conditional probabilities to Augite's gun killer distribution.
Approximate multiple deaths by independent flags given victims.

Raw ignores the opposing team's wounds. Force requires a flag when
the opposition takes no gun damage and this side loses a player to
gunfire. It forbids the flag for a last living actor who deals any
damage. Balance obeys these limits while preserving each side's
original flag probability where possible, moving equal fractions
of eligible mass between states. No change to the 36 marginals.
Compare a training-only constant per dead player. After uses actual
branches and is a retrospective diagnostic. Development only.
"""

import numpy as np
import pandas as pd
from augitelink16 import OLD, context, extend, selected
from augiteprice16 import (
    BASE,
    CACHE,
    FLAG,
    SAVE,
    SIMPLE,
    L,
    R,
    branches,
    choose_rows,
    design,
    extra,
    fit,
    forces,
    groups,
    injury,
    label,
)
from enstatitescore16 import FILE, OUT, PRIOR, assess_one, conditions, development, exchange, models, read, terms

FILE_OUT = CACHE / "enstatiteprice-branches-local.npz"


def actual(z):
    idx = label(z, *injury(z)[:2])[0]
    y = terms(exchange(z)[0])
    empty = y["empty"].reshape(-1, 2, 5).sum(2) > 0
    use = (idx // 6 + 3 * empty[:, 0]) * 9 + (idx % 6 + 3 * empty[:, 1])
    np.testing.assert_array_equal(BASE[use], idx)
    np.testing.assert_array_equal(FLAG[use], empty)
    return use, y


def adjust(raw, numbers, balance):
    p = raw.copy()
    for j in (0, 1):
        # Only states 3,4,5 admit flagged versions, three positions later.
        who, other = (L, R) if j == 0 else (R, L)
        a = np.flatnonzero((who >= 3) & (who <= 5))
        b = a + (27 if j == 0 else 3)
        np.testing.assert_array_equal(BASE[a], BASE[b])
        orig = p[:, b].sum(1, keepdims=True)
        total = p[:, a] + p[:, b]
        need = SIMPLE[other[a]] == 0
        ban = (numbers[:, j, None] == 1) & ~need
        free = ~(need | ban)
        new = np.where(need, total, np.where(ban, 0.0, p[:, b]))
        if balance:
            delta = orig - new.sum(1, keepdims=True)
            room = np.where(delta > 0, total - new, new) * free
            new += room * (delta / room.sum(1, keepdims=True).clip(1e-20)).clip(-1, 1)
        p[:, a] = total - new
        p[:, b] = new
        assert np.abs(p[:, a][:, need]).max() < 1e-10
        assert np.abs(p[:, b][ban]).max() < 1e-10
    np.testing.assert_allclose(p @ np.eye(36)[BASE], raw @ np.eye(36)[BASE], atol=1e-8)
    assert p.min() > -1e-9
    return p.clip(0, 1)


def mark(q, x):
    # Keep Augite killer identities. Import the Exchange conditional
    # probability of dealing no damage given each incoming killer.
    kill = q[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3)
    frac = x[:, :, :5, 5] / x[:, :, :5].sum(3).clip(1e-30)
    return kill * frac


def forecast(z, m, s, rate, numbers):
    q = models(PRIOR, z, m, s)["split"].astype(float)
    cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
    ctx = context(q, cross)
    est = models(FILE, z, m, s)
    death = q[:, :, 10:20].sum(2, keepdims=True)
    costs = {k: mark(q, est[k].astype(float)) for k in ("flat", "independent")}
    costs["fixed"] = death * rate[:, None, None]
    out = {}
    for k, cost in costs.items():
        v = extend(ctx, q, cost)
        if k == "flat":
            out["raw"] = v
            out["force"] = adjust(v, numbers, False)
        out[k] = adjust(v, numbers, True)
    return out


def main():
    z = read()
    d = development()[0]
    m = z["dt"] == 16
    frame = d.iloc[z["r"]].reset_index(drop=True)
    fr = frame.iloc[m].reset_index(drop=True)
    here = dict(r=z["r"][m])
    use, y = actual(z)
    truth = np.eye(81)[use[m]]
    win = z["win"][m].astype(float)
    base = branches(z, True)
    x = design(z, d)[0]
    sel = choose_rows(z)
    _, ally, enemy = forces(z)
    numbers = np.c_[enemy, ally][m]
    add = extra(z, "any")
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    masks = conditions(z, m)
    keep = dict(all=np.ones(m.sum(), bool), cross=masks["cross"].any(1), single=masks["single"].any(1))
    rows = []
    with np.load(SAVE) as f:
        for k, a in save.items():
            np.testing.assert_array_equal(a, f[k])
        for s, cv in groups(d, dict(r=z["r"], frame=frame)):
            rate = np.zeros(m.sum())
            for tr, te in zip(*cv, strict=True):
                a = tr & sel
                rate[te[m]] = y["empty"][a].sum() / y["death"][a].sum()
            prior = f[s + "_base_rates"][:, BASE]
            price = fit(z["win"], x, base, add, use, sel, cv, m)
            q = forecast(z, m, s, rate, numbers)
            scores = {k: (p * price).sum(1) for k, p in q.items()}
            scores["prior"] = (q["flat"] * prior).sum(1)
            scores["state"] = f[s + "_base_state"]

            def joint(p, v):
                return np.concatenate([p * v, p * (1 - v)], 1)

            both = {k: joint(p, price) for k, p in q.items()}
            both["prior"] = joint(q["flat"], prior)
            post = dict(flat=(truth * price).sum(1), prior=(truth * prior).sum(1), before=scores["flat"])
            for tag, h in keep.items():
                for task, a, p in (
                    ("win", win, scores),
                    ("joint", truth, q),
                    ("flags", truth @ FLAG, {k: v @ FLAG for k, v in q.items()}),
                    ("both", joint(truth, win[:, None]), both),
                    ("after", win, post),
                ):
                    assess_one(rows, here, fr, s, h, tag, task, a, p, "flat")
            save[s + "_price"] = price
            save[s + "_law"] = q["flat"]
            save[s + "_prior"] = scores["prior"]
            print(s, {k: round(float(((v - win) ** 2).mean()), 8) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "enstatiteprice.csv", index=False, float_format="%.9f")
    np.savez(FILE_OUT, **save)


if __name__ == "__main__":
    main()
