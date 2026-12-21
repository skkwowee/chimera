"""Conditional opponent choice given the player's first gun HP event.

Fit a shared multinomial logit over live opponents inside each outer
development training fold, once for outgoing damage, once for incoming.
A second logistic fit on those realized training pairs estimates early
versus late. Every held player gets all eligible choices. The unique
observed pair is never needed for prediction. Marginal incidence
comes from the existing Wake actor. It includes tied events, which
are scarce and count as outside in Maple. Aim uses range and both
headings. Full adds sight, step and gun proxies, impairment, damage,
response motion and allied support. Compare the earlier sample and
a teammate permuted in the added fields. Inputs end at the pause.
"""

import numpy as np
from history16 import OUT
from maplegrid16 import FILE
from oaknet16 import SPLITS, read
from scipy.optimize import minimize
from scipy.special import expit
from wakenet16 import path as wake


def model(x, live, rows, actor, label):
    m = len(rows)
    v = x[rows, actor].astype(float)
    active = live[rows, actor]
    which = label[rows, actor]
    assert (which < 10).all()
    q = np.arange(m)
    slot = which % 5
    assert active[q, slot].all()
    wide = v.reshape(m * 5, -1)
    width = wide.shape[1]

    def obj(beta):
        score = (wide @ beta).reshape(m, 5)
        score[~active] = -1e4
        score -= score.max(1, keepdims=True)
        pr = np.exp(score)
        pr /= pr.sum(1, keepdims=True)
        loss = -np.log(pr[q, slot].clip(1e-18)).sum()
        pr[q, slot] -= 1
        return loss + 4 * (beta @ beta), wide.T @ pr.ravel() + 8 * beta

    params = minimize(obj, np.zeros(width), method="L-BFGS-B", jac=True, options={"maxiter": 35})
    link = v[q, slot]
    link = np.column_stack([np.ones(m), link])
    y = (which < 5).astype(float)

    def binary(beta):
        u = link @ beta
        penalty = beta * 8
        penalty[0] = 0
        loss = np.logaddexp(0, u).sum() - u @ y + 0.5 * (beta @ penalty)
        return loss, link.T @ (expit(u) - y) + penalty

    clock = minimize(binary, np.zeros(width + 1), method="L-BFGS-B", jac=True, options={"maxiter": 35})
    assert np.isfinite(params.fun) and np.isfinite(clock.fun)
    return params.x, clock.x


def assign(x, ok, b, c):
    score = x @ b
    score[~ok] = -1e4
    score -= score.max(2, keepdims=True)
    prob = np.exp(score) * ok
    prob /= prob.sum(2, keepdims=True).clip(min=1)
    early = expit(x @ c[1:] + c[0])
    return np.concatenate([early * prob, (1 - early) * prob], 2)


def run(z, g, s, k):
    tr, te = z[s + "_train"], z[s + "_test"]
    mask = te.any(0)
    r = z["r"][mask]
    with np.load(wake(s, "joint")) as f:
        np.testing.assert_array_equal(r, f["r"])
        incidence = f["actor"][:, :, 4:6].astype(float)
    grid = g["grid"][:, :, 2 if k == "older" else 3].astype("f")
    if k == "aim":
        grid = grid[:, :, :8]
    if k == "wrong":
        grid[:, :, 8:] = grid[np.arange(len(grid))[:, None], g["swap"], 8:]
    if k == "quiet":
        grid = grid[:, :, [*range(8), 16, 17, 18]]
    x = grid.reshape(len(grid), 10, 5, -1)
    ok = g["valid"].reshape(len(grid), 10, 5)
    out = np.zeros((len(grid), 10, 2, 10), "f")
    for j in range(2):
        target = g["label"][:, :, j]
        a, b = np.where(target < 10)
        for train, test in zip(tr, te, strict=True):
            keep = train[a]
            beta, clock = model(x, ok, a[keep], b[keep], target)
            out[test, :, j] = assign(x[test], ok[test], beta, clock)
    p = out[mask] * incidence[..., None]
    p = np.concatenate([p, 1 - incidence[..., None]], 3)
    assert np.isfinite(p).all() and p.min() >= 0
    np.testing.assert_allclose(p.sum(3), 1, atol=1e-6)
    np.savez(OUT / f"maplechoice-{s}-{k}-local.npz", r=r, edges=p.astype("f"))
    print(s, k, flush=True)


if __name__ == "__main__":
    z = read()
    with np.load(FILE) as f:
        g = dict(f)
    np.testing.assert_array_equal(z["r"], g["r"])
    for s in SPLITS:
        for k in ("full", "aim") + (("wrong", "older", "quiet") if s == "strict" else ()):
            run(z, g, s, k)
