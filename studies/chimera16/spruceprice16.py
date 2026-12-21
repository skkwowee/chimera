"""Do different kinds of second damage predict who wins the round?

Build a conditional outcome table on each outer training fold. Adjust for
live counts, HP, armor, team gear, elapsed time and their interactions
before estimating residuals for first-damage side and type of second
link. Ridge shrinkage for rare exchanges. The no-first state is the
reference. Compare holding only the first side fixed with retaining the
full relationship. Test all held clocks using predictions only. A separate
retrospective table describes the actual sequences and cannot measure
an effect of a player decision. All observations are development only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from oaknet16 import read
from reednet16 import FIGHT, RESPONSE, SIDE
from shoalscore16 import checks
from sprucegrid16 import GRID
from sprucenet16 import MAIN, SPLITS, path

KINDS = ["return", "focus", "switch", "cover", "divert", "other_same", "other_reverse", "single"]
TASKS = ["win", "t_alive", "ct_alive", "trade", "fall", "open"]


def observed(d, h, z, g):
    r = z["r"]
    f = d.iloc[r].reset_index(drop=True)
    live = z["live"]
    q = h[r, -1]
    alive = live.reshape(len(r), 2, 5).sum(2)
    key = q[..., 5:8] * live[:, :, None]
    team = key.reshape(len(r), 2, 5, 3).sum(2) / np.array([100.0, 100.0, 5000.0])
    time = f.seconds.to_numpy() / 90
    state = np.c_[alive, team.reshape(len(r), -1), time]
    x = np.c_[np.ones(len(r)), state, *(state[:, j, None] * state[:, j:] for j in range(state.shape[1]))]
    code = z["code"]
    fight = FIGHT[code]
    y = np.c_[f.win.to_numpy(), fight == 1, fight == 2, RESPONSE[code] == 2, fight >= 3, fight > 0].astype(float)
    hit = g["first"] < 100
    side = g["first"] % 50 // 25
    group = side * 8 + g["rel"]
    u = np.eye(16)[group] * hit[:, None]
    mass = u.reshape(len(r), 2, 8).sum(2)
    rows = []
    for k, name in enumerate(KINDS):
        m = hit & (g["rel"] == k)
        us = side[m] + 1
        is_first = SIDE[code[m]] == us
        rows.append(
            dict(
                split="strict",
                scope="observed",
                task=name,
                n=m.sum(),
                t=(us == 1).sum(),
                win=(y[m, 0] == (us == 1)).mean(),
                same_open=is_first.mean(),
                opener_alive=(fight[m] == us).mean(),
                traded=(is_first & (y[m, 3] > 0)).mean(),
                series_n=f.series[m].nunique(),
            )
        )
    return f, x, y, u, mass, rows


def law(r, s, k):
    with np.load(path(s, k)) as f:
        np.testing.assert_array_equal(r, f["r"])
        m = f["first"][:, :100].astype(float).reshape(len(r), 2, 2, 25).sum((1, 3))
        parts = f["side_types"].astype(float)
    rest = m - parts.sum(2)
    assert rest.min() >= -1e-6
    u = np.concatenate([parts, rest[..., None]], 2).reshape(len(r), 16)
    return u, m


def fit(z, s, f, x, y, u, mass, rows):
    tr, te = z[s + "_train"], z[s + "_test"]
    use = te.any(0)
    r = z["r"][use]
    q = f[use].reset_index(drop=True)
    assert not (tr & te).any() and te.sum(0).max() == 1
    laws = {
        k: law(r, s, k) for k in MAIN + (("wrong", "team", "lag", "still", "quiet", "blank") if s == "strict" else ())
    }
    preds = {k: np.zeros_like(y[use]) for k in ["state", "first", "unpriced"] + list(laws)}
    for train, test in zip(tr, te, strict=True):
        hold = test[use]
        if not hold.any():
            continue

        def ridge(cols, lam, train=train):
            a = cols[train]
            return np.linalg.solve(a.T @ a + np.diag(lam), a.T @ y[train])

        penalty = np.r_[0.01, np.full(x.shape[1] - 1, 8.0)]
        base = ridge(x, penalty)
        a = ridge(np.c_[x, mass], np.r_[penalty, 20.0, 20.0])
        b = ridge(np.c_[x, u], np.r_[penalty, np.full(16, 20.0)])
        preds["state"][hold] = x[test] @ base
        preds["first"][hold] = np.c_[x[test], laws["reply"][1][hold]] @ a
        # Compare against the training mixture of responses by side.
        conditional = u[train].sum(0).reshape(2, 8) / mass[train].sum(0)[:, None]
        mix = laws["reply"][1][hold, :, None] * conditional
        preds["unpriced"][hold] = np.c_[x[test], mix.reshape(-1, 16)] @ b
        for k, (p, _) in laws.items():
            preds[k][hold] = np.c_[x[test], p[hold]] @ b
    bank = {k: dict(zip(TASKS, ((v.clip(0, 1) - y[use]) ** 2).T, strict=True)) for k, v in preds.items()}
    tests = [(k, "reply") for k in bank if k != "reply"] + [("state", "first")]
    for policy in ("clock", "review"):
        checks(rows, s, q, "all", bank, tests, r >= 0, policy)
    np.savez(OUT / f"spruceprice-{s}-local.npz", r=r, **preds)
    print(s, flush=True)


if __name__ == "__main__":
    z = read()
    d, h = development()[:2]
    with np.load(GRID) as a:
        np.testing.assert_array_equal(z["r"], a["r"])
        g = {k: a[k] for k in ("first", "rel")}
    f, x, y, u, mass, rows = observed(d, h, z, g)
    for s in SPLITS:
        fit(z, s, f, x, y, u, mass, rows)
    pd.DataFrame(rows).to_csv(OUT / "spruceprice.csv", index=False, float_format="%.10f")
