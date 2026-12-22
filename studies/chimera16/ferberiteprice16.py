"""Ferberite. Price all roles against the next casualty alone.

Refit a logistic round model for the original killer's team on
one random eligible reading per original kill. At test, integrate
over each predicted set of gun kills. Include whether each role
occurred, pairs of roles, and minimum changes in numbers alive.
The two ally flags are binary, so this can undercount deaths.
Separately price the first directed gun death alone, using the
initial health, armor and equipment of its participants. Tied
first events average the training features. Compare against the
Hausmannite trade, double and survival price and against ignoring
the possible futures. Strict withholds both teams, event and map.
Fixed prediction series bootstrap, development only.
"""

import numpy as np
import pandas as pd
from ferberiteduel16 import CACHE, DST, SRC, local
from ferberiteroles16 import CROSS
from ferberitescore16 import (
    BITS,
    DUEL,
    OUT,
    ROLES,
    STEP,
    assess_one,
    development,
    gather,
    labels,
    read,
    slices,
    targets,
    times,
)
from hausmanniteprice16 import SAVE, design, expit, groups, logistic, standard

FILE = CACHE / "ferberiteprice-odds-local.npz"


def choose_rows(z):
    select = np.zeros(len(z["r"]), bool)
    shuffle = np.random.default_rng(16).permutation(len(select))
    select[shuffle[np.unique(z["anchor"][shuffle], return_index=True)[1]]] = True
    return select


def forces(z):
    x = z["state"][np.arange(len(z["r"]))[:, None], local(z)]
    live = x[:, :, 5] > 0
    return x, live[:, 5:].sum(1)[:, None], live[:, :5].sum(1)[:, None]


def counts(ours, foes):
    return np.stack([ours == 0, foes == 0, ours > foes, ours < foes, ours == foes], -1).astype(float)


def roles(z):
    x, ally, enemy = forces(z)
    after = counts(ally - BITS[:, :2].sum(1), enemy - BITS[:, 2:].sum(1))
    fields = np.broadcast_to(np.c_[BITS * 4, CROSS * 2], (len(x), 16, 10))
    return np.concatenate([fields, 3 * after], -1)


def first(z):
    x, ally, enemy = forces(z)
    positive = np.r_[SRC >= 5, False]
    negative = np.r_[SRC < 5, False]
    victim = x[:, np.r_[DST, 0]]
    source = x[:, np.r_[SRC, 0]]
    base = np.broadcast_to(4 * np.c_[positive, negative], (len(x), 51, 2))
    after = counts(ally - negative, enemy - positive)
    a = np.stack(
        [v for who in [source, victim] for v in [who[:, :, 5] / 50, who[:, :, 6] / 50, who[:, :, 7] / 2250]], 2
    )
    return np.concatenate([base, 3 * after, a * (positive * 1.0 - negative)[None, :, None]], 2)


def price(z, x, v, y, select, cv):
    observed = (v * y[:, :, None]).sum(1)
    out = np.empty(v.shape[:2])
    for tr, te in zip(*cv, strict=True):
        a = np.flatnonzero(tr & select)
        b = np.flatnonzero(te)
        g = standard(x[np.r_[a, b]], np.arange(len(a)))
        u = g[: len(a)]
        w = g[len(a) :]
        fit = logistic(np.c_[u, observed[a]], z["win"][a], penalty=100)
        out[b] = expit((w @ fit[: w.shape[1]])[:, None] + v[b] @ fit[w.shape[1] :])
    return out


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    x = design(z, d)[0]
    lag = times(z)
    idx, _, _ = targets(z, lag)
    role = roles(z)
    one = first(z)
    y = labels(lag)[:, 1]
    select = choose_rows(z)
    rows = []
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        old = gather(SAVE, z, s)
        q = gather(ROLES, z, s)
        pair = gather(DUEL, z, s)
        multi = price(z, x, role, np.eye(16)[idx], select, cv)
        init = price(z, x, one, y, select, cv)
        pred = {k: (v[:, :16] * multi).sum(1) for k, v in q.items()}
        pred.update(
            {
                "death_" + k: (v[:, 1] * init).sum(1)
                for k, v in pair.items()
                if k in ("direct", "stage", "frozen", "alone")
            }
        )
        pred.update(state=old["state"], prior=old["stage"], early=old["early"])
        pred["half"] = (pred["prior"] + pred["stage"]) / 2
        pred["blend"] = (pred["stage"] + pred["direct"]) / 2
        pred["start"] = pred["stage"][z["anchor"]]
        save[s + "_prices"] = multi
        save.update({s + "_" + k: pred[k] for k in ("stage", "direct", "death_direct", "prior", "state")})
        for t in STEP:
            for tag, h in slices(z, t):
                assess_one(rows, z, frame, s, h, tag, "win", z["win"], pred, "stage")
            if t == 16:
                print(
                    s,
                    {
                        k: round(float(((u[z["dt"] == t] - z["win"][z["dt"] == t]) ** 2).mean()), 7)
                        for k, u in pred.items()
                        if k in ("stage", "direct", "death_direct", "prior", "state")
                    },
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "ferberiteprice.csv", index=False, float_format="%.9f")
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
