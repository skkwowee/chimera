"""Hausmannite. Price the post-kill trade race for the killer's team.

Fit a single round model over all four observation times, with one
randomly selected available reading per kill for training, drawn
before fitting and independently of outcomes. Test all readings in
held series. Compare a state-only logistic model with the same inputs
plus the next double kill, trade and trader exposure. Integrate every
possible branch at inference. At each update reprice both forecasts
using the same current resources so that Frozen isolates use of old
geometry in the response distribution only. Early retains the initial
price and initial probabilities as a separate control. No inference
of awareness or decision quality. Development only.
"""

import numpy as np
import pandas as pd
from braunitestage16 import CACHE, groups
from hausmannitescore16 import FILE, OUT, STEP, assess_one, development, gather, outcomes, read
from phosgenitevalue16 import expit, logistic, standard
from ripplekit16 import travel

SAVE = CACHE / "hausmanniteprice-odds-local.npz"


def design(z, d):
    x = z["state"]
    live = x[:, :, 5] > 0
    n = len(x)
    row = np.arange(n)
    k = z["killer"]
    blue = k >= 5
    allies = live & ((np.arange(10) // 5) == blue[:, None])
    foes = live & ~allies
    hp = x[:, :, 5] / 100
    gear = (x[:, :, 7] / 4500).clip(max=1.4)
    armor = x[:, :, 6] > 0
    power = (0.28 + 0.35 * hp + 0.28 * gear + 0.16 * armor) * live
    dist = travel(d, dict(r=z["r"], now=x))[0][..., 0]
    near = np.exp(-dist / 825)
    w = expit(2 * ((near[:, 0, :5] - near[:, 1, :5]) * power[:, :5]).sum(1))
    around = w[:, None] * near[:, 0] + (1 - w[:, None]) * near[:, 1]
    local = power * around
    clock = z["compact"][:, 1] * 90
    parts = []
    for mask in (allies, foes):
        m = mask.sum(1)
        parts.extend(
            [
                m,
                m == 1,
                (mask * power).sum(1),
                (mask * power).sum(1) / m,
                (mask * hp).max(1),
                (mask * gear).sum(1) / m,
                (mask * armor).sum(1),
                (mask * local).sum(1),
                (mask * around).max(1),
                (mask * local).max(1),
                (mask * (x[:, :, 14] > 0)).sum(1),
                (mask * power * (x[:, :, 8] > 0)).sum(1),
            ]
        )
    size = allies.sum(1) - foes.sum(1)
    sign = 1.0 - 2 * blue
    diff = (allies * power).sum(1) - (foes * power).sum(1)
    pressure = (allies * local).sum(1) - (foes * local).sum(1)
    short = np.exp((clock - 115) / 18)
    data = np.c_[
        *parts,
        blue,
        sign * short,
        sign * clock,
        size,
        diff,
        pressure,
        pressure * short,
        size / live.sum(1),
        diff / live.sum(1),
        diff * (size == 0),
        size * short,
        z["compact"][:, 3:11],
        z["blocked"],
        z["age"],
    ]
    trade = np.arange(22) % 11 < 10
    double = np.arange(22) >= 11
    lost = trade & (np.arange(22) % 11 % 2 == 1)
    change = np.c_[trade, double, lost, trade & double].astype(float)
    state = np.broadcast_to(change, (n, 22, 4))
    trader = ((np.arange(22) % 11) // 2).clip(max=4)[None, :] + 5 * (1 - blue[:, None].astype(int))
    delta = np.stack(
        [
            power[row, k, None] * trade,
            local[row, k, None] * trade,
            (allies.sum(1)[:, None] == 1) & trade,
            (foes.sum(1)[:, None] == 1) & double,
            local[row[:, None], trader] * trade,
            power[row[:, None], trader] * lost,
        ],
        2,
    )
    return data, np.concatenate([4.0 * state, 2.0 * delta], axis=2)


def train(z, x, v, choice, cv):
    idx = outcomes(z)
    row = np.arange(len(x))
    target = v[row, idx]
    y = z["win"]
    state = np.zeros(len(x))
    prices = np.zeros((len(x), 22))
    for tr, te in zip(*cv, strict=True):
        a = tr & choice
        h = np.flatnonzero(a)
        b = np.flatnonzero(te)
        m = np.r_[h, b]
        g = standard(x[m], np.arange(len(h)))
        u = g[: len(h)]
        w = g[len(h) :]
        beta = logistic(np.c_[u, target[a]], y[a], penalty=100)
        state[b] = expit(w @ logistic(u, y[a], penalty=100))
        prices[b] = expit((w @ beta[: w.shape[1]])[:, None] + v[b] @ beta[w.shape[1] :])
    return prices, state


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    choose = np.zeros(len(frame), bool)
    shuffle = np.random.default_rng(16).permutation(len(frame))
    choose[shuffle[np.unique(z["anchor"][shuffle], return_index=True)[1]]] = True
    x, v = design(z, d)
    rows = []
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        p = gather(FILE, z, s)
        prices, state = train(z, x, v, choose, cv)
        preds = {k: (q[:, :22] * prices).sum(1) for k, q in p.items()}
        preds.update(state=state, early=preds["stage"][z["anchor"]], oldstate=state[z["anchor"]])
        for dt in STEP:
            h = z["dt"] == dt
            assess_one(rows, z, frame, s, h, "tick" + str(dt), "win", z["win"], preds, "stage")
            print(
                s,
                dt,
                {
                    k: round(float(((v[h] - z["win"][h]) ** 2).mean()), 6)
                    for k, v in preds.items()
                    if k in ("stage", "direct", "early", "state", "frozen")
                },
                flush=True,
            )
        save.update({s + "_" + k: preds[k] for k in ("stage", "early", "frozen", "state")})
    pd.DataFrame(rows).to_csv(OUT / "hausmanniteprice.csv", index=False, float_format="%.9f")
    np.savez_compressed(SAVE, **save)


if __name__ == "__main__":
    main()
