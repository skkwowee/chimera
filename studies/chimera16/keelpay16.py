"""What changes when we train the five-second continuation value by round?

Fit the round winner given state and one of 29 possible futures. Cross
two timing bins, the opening shooter team, the second kill category
and opener survival. Add the outside alternative. Fit controls with
the first kill only, replies without survival and the new full law.
The role model also uses deviations of the hypothetical shooter and
victim from their living teammates' current equipment and posture.

Only training examples use realized branches to fit payoff functions.
Held estimates for every possible branch are saved locally. A separate
descriptive table uses observations, with equal weight per pause.
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from keelnet16 import DIED, REPLY, scheme, targets
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def path(split):
    return OUT / f"keelpay-{split}-local.npz"


def marks():
    state = np.r_[0, np.repeat(np.arange(1, 5), 7)]
    after = np.tile(REPLY, 4)
    rep = np.r_[0, after]
    dead = np.r_[0, np.tile(DIED, 4)]
    side = np.array([0, 1, -1, 1, -1])[state]
    result = side * np.array([0, 1, -1, -1])[rep]
    first = np.c_[4 * side, 1.75 * np.eye(5)[state]]
    sequence = np.c_[
        first,
        4 * result,
        1.75 * np.eye(4)[rep],
        side * (rep == 2),
        1.5 * np.eye(17)[np.where(state == 0, 0, 1 + 4 * (state - 1) + rep)],
    ]
    full = np.c_[sequence, 3 * dead * side, 1.75 * dead, 1.25 * np.eye(29)]
    return dict(first=first, sequence=sequence, full=full)


def sample(d):
    with np.load(FILE) as f:
        z = {k: f[k] for k in ("r", "tick", "delay", "pos", "reply", "valid")}
    r = z["r"]
    t = targets(z)
    s = z["pos"][:, 0]
    first = np.where(s == 50, 0, 1 + s // 25 + 2 * (z["delay"][:, 0] >= 64))
    code = np.where(first == 0, 0, 1 + 7 * (first - 1) + t)
    frame = d.iloc[r]
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    return z, code, group


def roles(z):
    with np.load(FILE) as f:
        live = z["valid"].reshape(-1, 10, 5).any(2)
        state = f["base"]
        site = f["site"]
        current = state[:, :, 2] * state[:, :, 16] * (state[:, :, 9] + state[:, :, 0] + f["front"][:, :, 1])
        view = current.reshape(len(live), 10, 5).max(2)
        pressure = current[:, 5 * J + I % 5].reshape(len(live), 10, 5).max(2)

        def pick(u):
            return u.reshape(len(live), 10, 5).max(2)

        own = np.stack(
            [
                pick(state[:, :, 18]),
                pick(state[:, :, 20]),
                pick(state[:, :, 16]),
                pick(site[:, :, 2]),
                pick(site[:, :, 0]),
                view,
                pressure,
            ],
            -1,
        )
    pool = live.reshape(-1, 2, 5).sum(2)
    avg = own.reshape(len(live), 2, 5, -1).sum(2) / pool[:, :, None]
    rel = own - avg[:, np.arange(10) // 5]
    sign = np.where(I < 5, 1.0, -1.0)

    def directed(by):
        slots = np.take_along_axis(rel, by[:, :, None], axis=1)
        return (np.concatenate([slots[:, I], slots[:, J]], 2) * sign[None, :, None] * 2).astype("f")

    return directed(np.broadcast_to(np.arange(10), live.shape)), directed(rotate(live))


def build(split):
    d = development()[0]
    z, code, group = sample(d)
    with np.load(FILE) as f:
        a, b = f[split + "_train"], f[split + "_test"]
    use = b.any(0)
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        x, y = f["base"].astype(float), f["win"].astype(float)
    with np.load(OUT / f"jettyearly-{split}-win-local.npz") as f:
        np.testing.assert_array_equal(z["r"][use], f["r"])
        direct = f["weighted_state"]
    real, wrong = roles(z)
    slot = z["pos"][:, 0]
    actor = real[np.arange(len(x)), np.minimum(slot, 49)] * (slot < 50)[:, None]
    templates = marks()
    n = use.sum()
    fits = {}
    w = {k: scheme(group, a, b, k).astype(float) for k in ("clock", "round", "root")}
    for step, (tr, te) in enumerate(zip(a, b, strict=True)):
        place = te[use]

        def put(key, value, place=place):
            fits.setdefault(key, np.zeros((n, *value.shape[1:])))[place] = value

        def solve(design, rule, tr=tr, step=step):
            model = LogisticRegression(C=0.04, solver="newton-cholesky", tol=2e-6, max_iter=60)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                model.fit(design, y[tr], sample_weight=w[rule][step, tr])
            assert model.n_iter_.max() < 60
            return model.coef_[0], model.intercept_[0]

        beta, bias = solve(x[tr], "round")
        np.testing.assert_allclose(expit(x[te] @ beta + bias), direct[place], atol=1e-7)
        for key in ["clock", "root", "full", "first", "sequence", "role"]:
            table = templates.get(key, templates["full"])
            design = np.c_[x[tr], table[code[tr]]]
            if key == "role":
                design = np.c_[design, actor[tr]]
            v, c = solve(design, key if key in ("clock", "root") else "round")
            j = x.shape[1]
            tail = j + table.shape[1]
            pred = (x[te] @ v[:j] + c)[:, None] + table @ v[j:tail]
            if key == "role":
                put("role", pred)
                put("bonus", real[te] @ v[tail:])
                put("wrong", wrong[te] @ v[tail:])
            else:
                put(key, expit(pred))
        if step % 20 == 0:
            print(split, step, flush=True)
    assert all(np.isfinite(v).all() for v in fits.values())
    np.savez(path(split), r=z["r"][use], **fits)


def score():
    d = development()[0]
    z, code, group = sample(d)
    frame = d.iloc[z["r"]]
    rows = []
    for k in np.unique(code):
        mask = code == k
        j = max(0, (k - 1) % 7)
        label = "none" if k == 0 else ["single", "same", "trade", "other"][REPLY[j]]
        lag = "none" if k == 0 else "early" if k <= 14 else "late"
        team = "none" if k == 0 else "T" if (k - 1) // 7 % 2 == 0 else "CT"
        assert k != 0 or (z["pos"][mask, 0] == 50).all()
        rows.append(
            dict(
                code=k,
                time=lag,
                shooter=team,
                next=label,
                dead=DIED[j] if k else -1,
                pauses=mask.sum(),
                rounds=np.unique(group[mask]).size,
                t_win=frame.win.to_numpy()[mask].mean(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "keelpay.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    arg = p.parse_args()
    if not arg.score:
        for key in [arg.split] if arg.split else SPLITS:
            build(key)
    if not arg.split:
        score()
