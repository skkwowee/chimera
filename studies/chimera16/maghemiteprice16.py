"""Maghemite. Can other simultaneous duels change the round price?

Compare the extra crossfire features with empty or borrowed columns
at the same width, then price each joint double, trade and survival
distribution with the Hausmannite training fits. Separately fit win
odds conditional on which quiet rival damages which opponent first.
Characterize the source and victim by current equipment, health and
whether the victim is the killer. For tied contacts average the
training covariates. Weight the possible branches at inference by
the predicted distribution. Include the no-hit branch. Use one
random training reading per original kill and score all eligible
test readings. All inputs development spectator data. Fixed
prediction paired series intervals. No causal interpretation.
"""

import numpy as np
import pandas as pd
from hausmanniteprice16 import SAVE, design, expit, groups, logistic, standard, train
from maghemitecross16 import FILE
from maghemitefocus16 import OUT, PRIOR, STEP, assess_one, development, forecasts, gather, read, target, terms


def damage(z, x, y, choose, cv):
    n = len(x)
    ix = np.arange(n)[:, None]
    side = z["killer"][:, None] < 5
    i = np.arange(26)[None]
    striker = (i // 5) % 5 + 5 * side
    victim = i % 5 + 5 * (~side)
    src = z["state"][ix, striker]
    dst = z["state"][ix, victim]
    active = np.broadcast_to(i < 25, victim.shape)
    v = (
        np.stack(
            [
                4 * active,
                2 * (victim == z["killer"][:, None]),
                src[:, :, 5] / 50,
                src[:, :, 7] / 2250,
                dst[:, :, 5] / 50,
                dst[:, :, 7] / 2250,
                2 * (dst[:, :, 5] < 45),
                2 * (src[:, :, 5] < 45),
            ],
            2,
        )
        * active[:, :, None]
    )
    observed = (v * y[:, 6:32, None]).sum(1)
    out = np.empty((n, 26))
    for tr, te in zip(*cv, strict=True):
        a = np.flatnonzero(tr & choose)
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
    quiet, _, y = target(z)
    x, v = design(z, d)
    choose = np.zeros(len(x), bool)
    shuffle = np.random.default_rng(16).permutation(len(x))
    choose[shuffle[np.unique(z["anchor"][shuffle], return_index=True)[1]]] = True
    actual = terms(z, y)
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        prices, state = train(z, x, v, choose, cv)
        other = damage(z, x, y, choose, cv)
        old = gather(SAVE, z, s)
        np.testing.assert_allclose(state, old["state"], atol=1.0e-6)
        pred = forecasts(z, s) | gather(FILE, z, s)
        names = {k: terms(z, w) for k, w in pred.items()}
        win = {k: (w["joint"] * prices).sum(1) for k, w in names.items()}
        win.update({k: old[k] for k in ("state", "early", "stage", "frozen")})
        win["prior_direct"] = (gather(PRIOR, z, s)["direct"][:, :22] * prices).sum(1)
        for k in ("direct", "compete", "pool", "link"):
            win[k + "_damage"] = (names[k]["edge"] * other).sum(1)
        win["half"] = (win["compete"] + win["stage"]) / 2
        win["with_damage"] = (win["compete"] + win["compete_damage"]) / 2
        for dt in STEP:
            h = z["dt"] == dt
            tag = "tick" + str(dt)
            assess_one(rows, z, frame, s, h, tag, "win", z["win"], win, "compete")
            if dt != 16:
                continue
            m = h & quiet.any(1)
            assess_one(rows, z, frame, s, m, "quiet", "win", z["win"], win, "compete")
            for k, b in actual.items():
                assess_one(rows, z, frame, s, m, tag, k, b, {p: w[k] for p, w in names.items()}, "compete")
            print(
                s,
                {
                    k: round(float(((v[h] - z["win"][h]) ** 2).mean()), 7)
                    for k, v in win.items()
                    if k in ("link", "compete", "direct", "stage", "state", "compete_damage")
                },
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "maghemiteprice.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
