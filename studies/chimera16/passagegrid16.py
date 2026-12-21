"""From five-second casualties and C4 access to four competing outcomes.

Fifteen seconds from a regular preplant pause, score a recorded plant
on either site before all other labels, a no-plant T or CT round end,
or a continuing preplant. Clock and all geometry are fixed at the pause.
No prediction of the winner is needed for a round already over in an
observed outcome, but membership in that outcome must itself be forecast.
"""

import numpy as np
import pandas as pd
from breachgrid16 import grid
from commitjoint16 import data
from defuseaudit16 import round_limits
from history16 import OUT, development
from leanforce16 import models


def read():
    with np.load(OUT / "passagegrid-local.npz") as f:
        return dict(f)


def target(d, g, t, b):
    r = g["r"]
    end = round_limits(d)[r]
    now = d.seconds.to_numpy()[r]
    left = 115 - now
    win = d.win.to_numpy()[r]
    plant = b["delay"]
    dest = b["site"] != t["site"]
    out = {}
    for dt in [5, 10, 15, 20]:
        y = np.select([plant <= dt, end <= dt * 64], [1 + dest.astype(int), 3 + win.astype(int)], default=0)
        assert not ((plant <= dt) & (plant * 64 > end)).any()
        out["y" + str(dt)] = y
    np.testing.assert_array_equal(b["state"] == 3, np.isin(out["y5"], [1, 2]))
    np.testing.assert_array_equal(out["y15"][out["y5"] != 0], out["y5"][out["y5"] != 0])
    return dict(**out, remaining=end, win=win, left=left, delay=plant)


def current(d, h, g):
    r = g["r"]
    pre, x, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    base = np.c_[x[r], book["count"][r], book["skilled"][r, 0]]
    n = len(r)
    live = g["live"]
    count = live.reshape(n, 2, 5).sum(2)
    left = 115 - g["clock"]
    c = g["carrier"]

    def sides(x):
        return x.reshape(n, 2, 5).sum(2)

    def best(x):
        return x.reshape(n, 2, 5).max(2)

    def pair(x):
        return x.reshape(n, 2, 25).max(2)

    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        s = f["state"]
        activity = s[:, :, 2] * s[:, :, 16]
        near = s[:, :, 0]
        threat = activity * near
        primary = s[:, :, 9] * activity
        predicted = np.maximum(f["forward"][:, :, 0], f["side"][:, :, :2].max(2))
        plus = predicted * activity
        open_line = s[:, :, 13]
        opponents = (threat + primary + plus).reshape(n, 10, 5).max(2)
    tleft = np.exp(-left / 12)
    hp = g["health"] * live
    budget = g["gear"] * live
    last = count == 1
    amount = sides(hp)
    end = np.c_[
        np.exp(-left / 30),
        tleft,
        left <= 15,
        left <= 5,
        left <= 10,
        last,
        count,
        1 / count,
        amount,
        sides(budget),
        best(hp),
        best(budget),
        sides(opponents),
        best(opponents),
        pair(near),
        pair(near * activity),
        pair(primary),
        pair(plus),
        pair(open_line),
        last * best(opponents),
        last * pair(near),
        count * tleft[:, None],
    ]
    route = g["route"]
    close = np.exp(-route / 1000) * live[:, None]
    spread = close[:, 0] - close[:, 1]
    face = g["align"][:, 0, :, 0] - g["align"][:, 1, :, 0]
    step = g["step"][:, 0, -1] - g["step"][:, 1, -1]
    role = g["confidence"]

    def look(x):
        return np.c_[sides(live * x), sides(x * close[:, 0]), sides(x * close[:, 1]), (c * x).sum(1)]

    choice = np.c_[
        role,
        look(spread),
        look(face),
        look(step),
        look(face * step),
        look(g["align"][:, 0, :, 3] - g["align"][:, 1, :, 3]),
    ]
    return dict(base=base, end=end, choice=choice)


def main():
    d, h, _, _ = development()
    b = grid()
    g, t = data()
    r = b["r"]
    np.testing.assert_array_equal(g["r"], r)
    out = target(d, g, t, b)
    x = current(d, h, g)
    assert all(np.isfinite(q).all() for q in x.values())
    np.savez(OUT / "passagegrid-local.npz", r=r, **out, **x)
    rows = []
    for dt in (5, 10, 15, 20):
        y = out[f"y{dt}"]
        for scope, idx in dict(
            all=r >= 0,
            other=b["state"] == 0,
            guard=b["state"] == 1,
            open=b["state"] == 2,
            planted=b["state"] == 3,
            deadline=out["left"] <= dt,
            away=~b["already"],
        ).items():
            for k, label in enumerate(["continue", "focus", "other_site", "ct_end", "t_end"]):
                take = idx & (y == k)
                rows.append(
                    dict(
                        dt=dt,
                        scope=scope,
                        outcome=label,
                        n=idx.sum(),
                        cases=take.sum(),
                        rate=take.sum() / idx.sum(),
                        t_win=out["win"][take].mean() if take.any() else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "passagegrid.csv", index=False)
    print(df.query("dt==15 and scope in ['all','deadline']").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
