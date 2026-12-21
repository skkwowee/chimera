"""Can first-damage supervision help predict who wins a gun duel?

Fit all unambiguous first-gun-kill pairs. Separately learn the direction
of the first damage on every interacting pair including nonfatal exchanges.
Use that second set of coefficients as the center of a quadratic penalty
in the first fit. Both regressions exclude the held data. No predicted
or actual pair label is an input. Scale the prior by 0.75 to allow
reversals. Exclude damage ties from auxiliary fits. Tied first kills share score mass.
Compare fitting at the same penalty without transfer and with weaker
regularization, rotated extra mechanics, or reversed auxiliary coefficients.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from costhurt16 import family
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from reticleboard16 import alignment
from reticledir16 import EXTRA, SUPPORT, joint, mat
from reticleevent16 import data
from scipy.optimize import minimize
from scipy.special import expit
from strandfit16 import SPLITS
from volleyfirst16 import folds
from volleygrid16 import read


def path(s):
    return OUT / f"shorerace-{s}-local.npz"


def contact(r):
    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        raw = np.nan_to_num(f["x"])
    with np.load(OUT / "costhurt-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        gun = family(f["held"])[:, I]
        armor = f["armor"][:, J] > 0
        helmet = f["helmet"][:, J] > 0
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        st = f["state"]
        cue = f["cue"]
    ready = st[:, :, 16]
    near = st[:, :, 0]
    align = st[:, :, 2]
    view = st[:, :, 9]
    v = raw[:, -1]
    hp = v[:, J, -1]
    z = v[:, I, 14:17] - v[:, J, 14:17]
    radius = np.linalg.norm(z, axis=2).clip(min=1)
    # Approximate damage scales for feature engineering, no game-engine
    # claim. Continuous breakpoints let the model learn when these matter.
    body = np.array([0, 110, 80, 35, 32, 31, 54, 26, 25], dtype="f")[gun]
    pierce = np.array([0, 0.98, 0.9, 0.78, 0.72, 0.75, 0.9, 0.53, 0.58], dtype="f")[gun]
    drop = np.exp(-radius * np.where(gun >= 6, 0.00017, 0.00005))
    injury = body * drop * np.where(armor, pierce, 1)
    head = body * 4 * drop * np.where(helmet, pierce, 1)
    one = expit((injury - hp) / 5) * ready
    two = expit((2 * injury - hp) / 5) * ready
    tap = expit((head - hp) / 5) * ready
    high = 1 / (1 + v[:, I, 2].clip(0, 1) * 30)
    sight = ready * (0.4 + 0.6 * view)
    a, f = alignment(v, 2)
    prev, b = alignment(raw[:, -4], 2)
    early, c = alignment(raw[:, -6], 2)
    speed = np.linalg.norm(v[:, I, 14:16] - raw[:, -4, I, 14:16], axis=2) / 14
    start = np.linalg.norm(raw[:, -4, I, 14:16] - raw[:, -5, I, 14:16], axis=2) / 14
    stop = np.clip(start - speed, -1, 1)
    settle = high * sight
    response = (align - st[:, :, 7]) * ready
    conflict = st[:, :, 3] * st[:, :, 17]
    metrics = [
        one,
        two,
        tap,
        one * align,
        tap * align,
        two * near,
        one * near,
        tap * near,
        one * view,
        tap * view,
        f * settle,
        b * settle,
        c * settle,
        prev * settle,
        early * settle,
        np.minimum(f, b) * settle,
        np.minimum(a, prev) * settle,
        (f - c) * sight,
        (a - early) * sight,
        a * conflict * sight,
        stop * align,
        stop * view,
        stop * a,
        high * near * align,
        settle * conflict,
        response * cue[:, :, 1],
        response * cue[:, :, 4],
        response * cue[:, :, 8],
        response * cue[:, :, 7],
        response * st[:, :, 15],
        response * conflict,
    ]
    left, right = sides(np.stack(metrics, axis=2).astype("f"))
    return left - right


def fit(x, y, pen, center=0):
    eye = np.eye(x.shape[1]) * pen
    # Whiten by a square root, not the inverse Hessian twice.
    L = np.linalg.cholesky(0.18 * (x.T @ x) + eye)
    inv = np.linalg.inv(L).T

    def loss(u):
        b = inv @ u
        z = x @ b
        d = b - center
        return np.logaddexp(0, z).sum() - z @ y + 0.5 * pen * (d @ d), inv.T @ (x.T @ (expit(z) - y) + pen * d)

    res = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=dict(ftol=1e-10, maxiter=80))
    assert res.success, res.message
    return inv @ res.x


def build(s):
    t = data()
    r = t["r"]
    d = development()[0]
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    with np.load(OUT / "reticleboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        core = mat(f, SUPPORT + EXTRA)
        peer = f["peer"]
        valid = f["valid"]
    add = contact(r)
    size = core.shape[2]
    x = np.concatenate([core, add], axis=2)
    del core
    q = np.flatnonzero(t["known"])
    a, b = sides(t["hurt"])
    h, j = np.where(a != b)
    assert valid[h, j].all()
    print(s, "kill", len(q), "hit", len(h), flush=True)
    y = t["kill"][q]
    yhit = (a[h, j] < b[h, j]).astype(float)
    models = ["direct", "ridge", "transfer", "inverted", "wrong", "aux"]
    probs = {k: np.zeros((use.sum(), 25)) for k in models}
    for wrong in [False, True]:
        if wrong:
            x[:, :, size:] = add[np.arange(len(r))[:, None], peer]
        kmat = x[q, t["pair"][q]].astype(float)
        hmat = x[h, j].astype(float)
        for idx, (tr, te) in enumerate(groups):
            assert not (tr & te).any()
            m = tr[q]
            n = tr[h]
            w = fit(hmat[n], yhit[n], 22)
            train = kmat[m]
            goal = y[m]
            prior = 0.75 * w
            b = fit(train, goal, 40, prior)
            if wrong:
                fits = dict(wrong=b)
            else:
                fits = dict(
                    transfer=b,
                    aux=w,
                    direct=fit(train, goal, 1 / 0.15),
                    ridge=fit(train, goal, 40),
                    inverted=fit(train, goal, 40, -prior),
                )
            test = x[te]
            for key, beta in fits.items():
                probs[key][te[use]] = expit(test @ beta)
            if idx % 20 == 0:
                print(wrong, idx, flush=True)
    with np.load(OUT / f"reticledir-{s}-local.npz") as f:
        np.testing.assert_array_equal(r[use], f["r"])
        base = f["support"]
        full = f["full"]
    bank = {key: joint(base, val) for key, val in probs.items()}
    np.savez(path(s), r=r[use], support=base, full=full, **bank)


def score():
    d = development()[0]
    t = data()
    g = read()
    rows = []
    with np.load(OUT / "edgeboard-local.npz") as f:
        opened = f["state"][:, :, 13].any(1)
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = dict(f)
        r = z.pop("r")
        ids = np.searchsorted(t["r"], r)
        np.testing.assert_array_equal(t["r"][ids], r)
        y = g["edge"][ids]
        a, b = sides(y)
        K = t["pair"][ids]
        err = {}
        for k, v in z.items():
            p, u = sides(v[:, :50])
            prob = p / (p + u).clip(min=1e-50)
            err[k] = dict(
                edge=((v[:, :50] - y) ** 2).sum(1) + (v[:, 50] - (g["k"][ids] < 0)) ** 2,
                side=(p.sum(1) - a.sum(1)) ** 2 + (u.sum(1) - b.sum(1)) ** 2 + (v[:, 50] - (g["k"][ids] < 0)) ** 2,
                direction=(prob[np.arange(len(ids)), K] - t["kill"][ids]) ** 2,
            )
        for task in err["support"]:
            for scope, mask in dict(all=r >= 0, open=opened[ids], hidden=~opened[ids]).items():
                if scope != "all" and s != "strict":
                    continue
                if task == "direction":
                    mask = mask & t["known"][ids]
                frame = d.iloc[r[mask]]
                w = np.full(len(frame), 1 / len(frame))
                for ref in z:
                    if ref == "transfer":
                        continue
                    old = err[ref][task][mask]
                    new = err["transfer"][task][mask]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=ref,
                            n=len(frame),
                            base=w @ old,
                            score=w @ new,
                            gain=w @ (old - new),
                            **compare(frame, old - new, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shorerace.csv", index=False)
    print(df.query("split=='strict' and scope=='all' and task!='edge'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
