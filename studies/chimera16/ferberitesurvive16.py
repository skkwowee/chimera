"""Ferberite. Assess survival and win price after the first gun death.

Compare the joint forecast of killer, victim and survival of the
new killer at tick 16. Hold the outcome horizon fixed at the
original deadline for a kill then add 96 ticks for survival.
Automatically include the no-event branch. Add survival to the
same conditional price design used for the first casualty.
Report its contribution to winner prediction and compare
the first-casualty price against the prior state and role
forecasts. Also test a simpler price by side
without the new killer and victim identities. All development.
"""

import numpy as np
import pandas as pd
from ferberitelife16 import CACHE, FILE, SRC, development, next_life, read, times
from ferberiteprice16 import (
    DUEL,
    OUT,
    STEP,
    assess_one,
    choose_rows,
    design,
    first,
    gather,
    groups,
    price,
    slices,
)
from ferberiteprice16 import FILE as PRICE
from ferberitescore16 import collapse

SAVE = CACHE / "ferberitesurvive-price-local.npz"


def unpack(z, p):
    v = p[:, :100].reshape(-1, 50, 2)
    pair = np.c_[v.sum(2), p[:, 100]]
    out = collapse(z, pair)
    safe = v[:, :, 0]
    fall = v[:, :, 1]
    out.update(joint=p, safe=safe.sum(1), caught=fall.sum(1), safe_actor=np.c_[safe @ np.eye(10)[SRC], 1 - safe.sum(1)])
    return out


def conditional(z, base):
    index = np.r_[np.arange(100) // 2, 50]
    v = base[:, index].copy()
    lost = np.arange(101) % 2 == 1
    fire = np.r_[SRC, 0][index]
    field = np.stack([4 * lost, 4 * lost * (fire >= 5)], 1)
    return np.concatenate([v, np.broadcast_to(field, (len(z["r"]), 101, 2))], 2)


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    x = design(z, d)[0]
    lag = times(z)
    y = next_life(z, lag)
    actual = unpack(z, y)
    one = first(z)
    who = conditional(z, one)
    sel = choose_rows(z)
    rows = []
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        pair = gather(DUEL, z, s)
        forecast = gather(FILE, z, s)
        pred = {k: unpack(z, p) for k, p in forecast.items()}
        prior = gather(PRICE, z, s)
        a = price(z, x, one, actual["pair"], sel, cv)
        b = price(z, x, who, y, sel, cv)
        side = price(z, x, one[:, :, :7], actual["pair"], sel, cv)
        win = {k: (b * p).sum(1) for k, p in forecast.items()}
        win.update({k + "_pair": (a * p[:, 1]).sum(1) for k, p in pair.items()})
        win.update(
            prior=prior["prior"],
            state=prior["state"],
            role=prior["stage"],
            side_only=(side * pair["direct"][:, 1]).sum(1),
            stage_only=(a * pred["stage"]["pair"]).sum(1),
        )
        win["combo"] = (win["stage"] + win["direct_pair"]) / 2
        np.testing.assert_allclose(win["direct_pair"], prior["death_direct"], atol=1.0e-6)
        save.update({s + "_" + k: win[k] for k in ("combo", "stage", "direct_pair", "prior", "state")})
        for t in STEP:
            for tag, h in slices(z, t):
                for key in ("stage", "direct_pair"):
                    assess_one(rows, z, frame, s, h, tag, "win", z["win"], win, key)
                for task in ("joint", "pair", "caught", "safe", "safe_actor"):
                    if tag != "tick16" and (s != "strict" or task not in ("joint", "safe_actor")):
                        continue
                    v = {k: p[task] for k, p in pred.items()}
                    if task == "pair":
                        v.update({k + "_original": p[:, 1] for k, p in pair.items() if k in ("stage", "direct")})
                    assess_one(rows, z, frame, s, h, tag, task, actual[task], v, "stage")
        h = z["dt"] == 16
        print(
            s,
            h.sum(),
            actual["caught"][h].sum(),
            actual["safe"][h].sum(),
            {
                k: round(float(((v[h] - z["win"][h]) ** 2).mean()), 7)
                for k, v in win.items()
                if k in ("stage", "direct", "direct_pair", "prior", "state", "side_only", "combo")
            },
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "ferberitesurvive.csv", index=False, float_format="%.9f")
    np.savez(SAVE, **save)


if __name__ == "__main__":
    main()
