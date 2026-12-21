"""Does a fast repeat or immediate lethal contact change the forecast?

Project the impact of additional action categories on T wins. Train ridge
regressions within the outer development folds, using side HP, equipment,
numbers, clock and interactions at the pause. In training add actual
first-kill time and side, seven reply and survival states, fast repeat and
lethal-first-damage indicators by side. At evaluation replace all action
columns with probabilities from the spectator state at pause, integrating
over hypothetical openers. No realized event in a prediction. Keep the
unblended first law throughout. Compare to a direct context regression.
All rows are spectator forecasts, pointwise intervals over series.
"""

import numpy as np
import pandas as pd
from beechnet16 import MAIN, SPLITS, immediate, opening, path
from history16 import OUT, development
from islegrid16 import I
from keelnet16 import read, scheme
from northprior16 import forecast
from shoalscore16 import checks
from yarncheck16 import metrics


def inputs(z, d, h):
    r = z["r"]
    f = d.iloc[r].reset_index(drop=True)
    live = z["valid"].reshape(len(f), 10, 5).any(2)
    alive = live.reshape(len(f), 2, 5).sum(2)
    now = h[r, -1]
    np.testing.assert_array_equal(live, now[:, :, 5] > 0)
    team = (now[:, :, 5:8] * live[..., None]).reshape(len(r), 2, 5, 3).sum(2) / [100, 100, 5000]
    basic = np.c_[alive, team.reshape(len(r), -1), f.seconds.to_numpy() / 90]
    state = np.c_[np.ones(len(r)), basic, *(basic[:, j, None] * basic[:, j:] for j in range(basic.shape[1]))]
    a, _, b = z["pos"].T
    t, _, u = z["delay"].T
    repeat = (b < 50) & (I[b.clip(max=49)] == I[a.clip(max=49)]) & (u - t <= 128)
    side = np.eye(3)[a // 25, :2]
    opening = np.eye(5)[np.where(a < 50, a // 25 + 2 * (t >= 64), 4), :4]
    detail = (opening[:, :, None] * np.eye(7)[z["outcome"]][:, None]).reshape(len(r), 28)
    return f, state, np.c_[opening, detail, side * repeat[:, None], side * immediate(z)[:, None]]


def run(rows, z, f, x, truth, s):
    tr, te = z[s + "_train"], z[s + "_test"]
    w = scheme(z["group"], tr, te, "root")
    use = te.any(0)
    r = z["r"][use]
    p = opening(s, r)
    first = p.reshape(len(r), 4, 25).sum(2)
    y = f.win.to_numpy()
    q = f[use].reset_index(drop=True)
    bank = {"state": np.zeros(len(r)), "first": np.zeros(len(r))}
    laws = {}
    for k in list(MAIN) + (["pose", "wrong", "team", "still", "quiet", "lag", "blank"] if s == "strict" else []):
        with np.load(path(s, k)) as h:
            np.testing.assert_array_equal(r, h["r"])
            branches = forecast(p, h["cond"].astype(float))[:, 1:]
            np.testing.assert_allclose(first, branches.reshape(len(r), 4, 7).sum(2), atol=1e-6)
            repeat = h["repeat"].astype(float).reshape(len(r), 2, 25).sum(2)
            laws[k] = np.c_[first, branches, repeat]
            if k == "full":
                touch = (p * h["touch"]).reshape(len(r), 2, 2, 25).sum((1, 3))
                laws[k] = np.c_[laws[k], touch]
    for a, b, v in zip(tr, te, w, strict=True):
        active = b[use]
        if not active.any():
            continue
        for key, end in [("state", 0), ("first", 4), ("fight", 32), ("repeat", 34), ("lethal", 36)]:
            # Each model is refitted with its current set of labels.
            train = np.c_[x[a], truth[a, :end]]
            lam = np.r_[0.01, np.full(x.shape[1] - 1, 8.0), np.full(end, 16.0)]
            co = np.linalg.solve((train.T * v[a]) @ train + np.diag(lam), train.T @ (v[a] * y[a]))
            for name, law in laws.items():
                if name != "full" and (end < 32 or end > law.shape[1]):
                    continue
                tag = key if name == "full" else key + "_" + name
                if tag not in bank:
                    bank[tag] = np.zeros(len(r))
                bank[tag][active] = np.c_[x[b], law[active, :end]] @ co
    costs = {k: metrics(y[use], v.clip(0, 1)) for k, v in bank.items()}
    tests = [
        ("state", "first"),
        ("state", "fight"),
        ("first", "fight"),
        ("fight", "repeat"),
        ("repeat", "lethal"),
        ("first", "lethal"),
        ("state", "lethal"),
    ] + [(k, k.split("_")[0]) for k in bank if "_" in k]
    for policy in ("review", "clock"):
        checks(rows, s, q, "all", costs, tests, r >= 0, policy)
    np.savez(OUT / f"beechpay-{s}-local.npz", r=r, **bank)
    print(s, flush=True)


if __name__ == "__main__":
    rows = []
    z = read()
    f, x, truth = inputs(z, *development()[:2])
    for s in SPLITS:
        run(rows, z, f, x, truth, s)
    pd.DataFrame(rows).to_csv(OUT / "beechpay.csv", index=False, float_format="%.10f")
