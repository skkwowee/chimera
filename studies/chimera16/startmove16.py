"""Do early steps explain sustained movement? Marginalize over both outcomes.

All slow players enter. Fit the same long movement target directly, or
condition on the short movement target in training. At test use the
forecast that a slot will cross 100 by two seconds. Test four seconds
of relative motion to distinguish a short pause from holding still.
Then hold the conditional site model fixed on its original eligible slots.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from commitwave16 import binary, data
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from startfocus16 import inputs, read


def path(h, r, i, j):
    w = h[r[i], -9:, j]
    step = np.diff(w[:, :, :3], axis=1)
    dist = np.linalg.norm(step, axis=2)
    moved = dist > 10
    yaw = (np.diff(w[:, :, 3], axis=1) + 180) % 360 - 180
    p = step[:, -1, :2]
    a = np.deg2rad(w[:, -1, 3])
    along = (np.cos(a) * p[:, 0] + np.sin(a) * p[:, 1]) / 60
    across = (np.sin(a) * p[:, 0] - np.cos(a) * p[:, 1]) / 60
    position = np.linalg.norm(w[:, -1, None, :3] - w[:, :, :3], axis=2)
    return np.c_[
        np.log1p(dist[:, -2:]) / 4,
        moved[:, -2:],
        (dist[:, -2:] < 1),
        along,
        abs(across),
        (np.cumsum(moved[:, ::-1], 1) == 0).sum(1) / 8,
        (dist[:, :-2] > 50).mean(1),
        ((abs(yaw) > 20) & ~moved).sum(1),
        np.log1p(position[:, [0, 4, 6]]) / 6,
        np.maximum(0, dist[:, -1] - dist[:, -2]) / 50,
        (dist[:, -1] > 35),
        abs(step[:, -1, 2]).clip(0, 60) / 40,
    ]


def study(d, h, n, g, t, z, side):
    r = t["r"]
    i, j, forms = inputs(g, h, z["slow"], side)
    y = z["end"][i, j]
    q = z["early"][i, j]
    with np.load(OUT / f"startfocus-{side}-local.npz") as f:
        p = f["full"]
        np.testing.assert_array_equal(f["i"] * 10 + f["j"], i * 10 + j)
    x = np.c_[forms["full"], path(h, r, i, j)]
    bank = {k: np.zeros(len(i)) for k in ("gear", "full", "history", "chain", "early")}
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        tr, te = a[i], b[i]
        if not te.any():
            continue
        for k, v in [("gear", forms["gear"]), ("full", forms["full"]), ("history", x)]:
            bank[k][te] = binary(v[tr], y[tr], v[te])
        bank["early"][te] = binary(x[tr], q[tr], x[te])
        fit = fitlog(np.c_[x[tr], q[tr] * 3], y[tr])
        s = x[te] @ fit.coef_[0, :-1] + fit.intercept_[0]
        chance = bank["early"][te]
        bank["chain"][te] = (1 - chance) * expit(s) + chance * expit(s + 3 * fit.coef_[0, -1])
        if it % 30 == 0:
            print(side, it, flush=True)
    assert all((v > 0).all() for v in bank.values())
    np.savez(OUT / f"startmove-{side}-local.npz", i=i, j=j, **bank)
    rows = []

    def score(task, scope, model, ref, index, y, pred, base):
        frame = d.iloc[r[index]]
        w = np.ones(len(frame)) / len(frame)
        loss = (pred - y) ** 2
        gain = (base - y) ** 2 - loss
        rows.append(
            dict(
                side=["T", "CT"][side],
                task=task,
                scope=scope,
                model=model,
                ref=ref,
                n=len(y),
                rate=y.mean(),
                forecast=pred.mean(),
                brier=loss.mean(),
                gain=gain.mean(),
                **compare(frame, gain, w),
            )
        )

    for scope, m in dict(
        all=i >= 0, core=r[i] < n, extra=r[i] >= n, still=g["stride"][i, -2:, j].sum(1) * 125 < 10, linked=z["ok"][i]
    ).items():
        for k, ref in [("full", "gear"), ("history", "full"), ("chain", "history"), ("chain", "gear")]:
            score("long", scope, k, ref, i[m], y[m], bank[k][m], bank[ref][m])
        score("short", scope, "history", "full", i[m], q[m], bank["early"][m], p[m])
    with np.load(OUT / "startlane-local.npz") as f:
        u, v, run, base, combined = (f[f"{k}_{side}"] for k in ("i", "j", "run", "stage", "combined"))
    back = np.searchsorted(i * 10 + j, u * 10 + v)
    np.testing.assert_array_equal(i[back] * 10 + j[back], u * 10 + v)
    aim = t["aim"][u, v]
    for name in ("history", "chain"):
        forecast = bank[name][back] * combined
        score("approach", "all", name, "lane", u, aim, forecast, run * combined)
        score("approach", "all", name, "stage", u, aim, forecast, run * base)
    return rows


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    z = read()
    rows = [row for s in (0, 1) for row in study(d, h, n, g, t, z, s)]
    pd.DataFrame(rows).to_csv(OUT / "startmove.csv", index=False)


if __name__ == "__main__":
    main()
