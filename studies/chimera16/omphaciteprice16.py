"""Omphacite. Can near-center targets help price rounds?

Fit the same 36 injury-contingent and direct logistic round models
as Riebeckite. Add signed contrasts between the initial killer's
side and their opponents from the very same risk set. Count players
with an open four-point sight probe at different angles. Weight
alignment by target range and gun readiness. Check the number of
distinct exposed targets plus return aim and proximity to a second
line. Trade and survival can affect the realized price through any
resulting state changes by the common injury deadline. Each team's
five players enter before taking contrasts. Old uses initial camera
readings and Pooled replaces opposing aim by its team maximum.
Prices never use the realized held state for prediction.
Development only, one sampled training reading per kill.
"""

import time

import numpy as np
import pandas as pd
from ferberiteduel16 import bank
from omphacitemodel16 import reverse, signals
from riebeckiteprice16 import (
    CACHE,
    OUT,
    SAVE,
    branches,
    choose_rows,
    design,
    development,
    groups,
    injury,
    label,
    loadkit,
    local,
    price,
    read,
)

FILE = CACHE / "omphaciteprice-odds-local.npz"
MAIN = ("base", "contact", "center", "contest")
TEST = ("old", "pool", "motion", "mute", "worker")


def fields(z, b, kit, key):
    s = signals(z, b, kit, key)
    screen, near, on, old, ready, wait, slow, brake, shot, foot, gun, err, miss = s.values()
    if key == "motion":
        slow, brake = slow & False, brake & False

    def contrast(p):
        return p[:, 5:].sum(1) - p[:, :5].sum(1)

    def actors(p):
        return contrast(p.max(2).astype(float))

    direct = ready * on
    foe = reverse(direct)
    incoming = reverse(screen)
    if key == "pool":
        foe = np.broadcast_to(foe.max(2, keepdims=True), foe.shape)
    if key == "worker":
        # Retain the shooter's screen but borrow the next ally's
        # readiness, firing and movement indicators when available.
        ok = (z["state"][np.arange(len(screen))[:, None], local(z), 5] > 0).reshape(-1, 5)
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        donor = (np.arange(5) + ok[:, order].argmax(2) + 1) % 5

        def alt(v):
            raw = v.max(2).reshape(-1, 5)
            return raw[np.arange(len(ok))[:, None], donor].reshape(len(v), 10, 1)

        ready, wait, shot, slow, brake = map(alt, (ready, wait, shot, slow, brake))
        direct = on * ready
        foe = reverse(direct)
    cols = [actors(screen), actors(screen & ~old)]
    if key != "contact":
        cols.extend(actors(v) for v in [err <= 15, near, on, direct])
    if key not in ("contact", "center"):
        cols.extend(
            actors(v)
            for v in [
                screen * shot,
                near * slow,
                near * brake,
                near * wait,
                on * old,
                direct * (1 - foe),
                screen * (1 - foe),
                screen * foot,
                screen * gun,
            ]
        )
        cols.extend([-contrast((incoming.sum(2) >= 2) * 1.0), -actors(foe)])
    u = np.column_stack(cols)
    return u[z["anchor"]] if key == "old" else u


def main():
    start = time.monotonic()
    z = read()
    b = bank(z)
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    kit = loadkit(z)
    x = design(z, d)[0]
    m = z["dt"] == 16
    select = choose_rows(z)
    y, t, _ = injury(z)
    idx = label(z, y, t)[0]
    truth = np.eye(36)[idx]
    v = branches(z, True)
    null = np.zeros((len(x), 1, 0))
    rows = []
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    cv = dict(groups(d, dict(r=z["r"], frame=frame)))
    for k in MAIN + TEST:
        u = x if k == "base" else np.c_[x, fields(z, b, kit, k)]
        assert np.isfinite(u).all()
        for s, pair in cv.items():
            if k not in MAIN and s != "strict":
                continue
            direct = price(z, u, null, np.ones((len(x), 1)), select, pair)[m, 0]
            rates = price(z, u, v, truth, select, pair)[m]
            if k == "base":
                with np.load(SAVE) as f:
                    for name in ("rates", "state"):
                        np.testing.assert_allclose(
                            f[s + "_base_" + name], rates if name == "rates" else direct, atol=1e-7
                        )
            save[s + "_" + k + "_rates"] = rates
            save[s + "_" + k + "_state"] = direct
            rows.append(
                dict(
                    split=s,
                    model=k,
                    n=len(direct),
                    inputs=u.shape[1],
                    observed=z["win"][m].mean(),
                    forecast=direct.mean(),
                    direct=((z["win"][m] - direct) ** 2).mean(),
                    clean=rates[:, 0].mean(),
                    win_after_one=rates[:, 18].mean(),
                    lose_one=rates[:, 3].mean(),
                )
            )
        print(k, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)
    pd.DataFrame(rows).to_csv(OUT / "omphaciteprice.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
