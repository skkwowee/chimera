"""Can 2-second manpower forecasts transfer to held teams and maps?

Fit the converged split design with or without changes in the number
alive. Fit using actual changes in training. At test time integrate
over two independent Poisson binomial distributions constructed from
out-of-fold death probabilities. No future labels enter prediction.
The model discards the identity of the lost players after predicting
their risk. Force treats unilateral elimination as a decisive result,
a deliberately simplified test that ignores possible intervening plants.
Point uses expected log odds. Network comparisons reuse the same
payoff model. No support roles here. All scores are T win probabilities.
Series intervals condition on the fitted models. Development only.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from deltarisk16 import SPLITS
from deltavalue16 import context
from estuaryvalue16 import standard, variants
from history16 import OUT, development, load_forecasts
from inletrole16 import fit, intercept
from leanwarn16 import first
from order16 import weights
from scipy.optimize import minimize
from scipy.special import expit
from volleyfirst16 import folds


def solution(x, winner, beta, eta):
    p = expit(eta)
    matrix = x.T @ (x * (p * (1 - p))[:, None])
    diag = np.full(len(matrix), 140.0)
    diag[0] = 0
    matrix.flat[:: len(matrix) + 1] += diag
    pre = np.linalg.inv(np.linalg.cholesky(matrix)).T
    start = np.pad(beta, (0, len(matrix) - len(beta)))

    def obj(u):
        move = pre @ u
        w = start + move
        pred = eta + x @ move
        loss = np.logaddexp(0, pred).sum() - winner @ pred + 0.5 * ((w * diag) @ w)
        grad = x.T @ (expit(pred) - winner) + diag * w
        return loss, grad @ pre

    opt = minimize(obj, np.zeros(len(matrix)), jac=True, method="L-BFGS-B", options=dict(ftol=1e-11, maxiter=60))
    assert opt.success and np.abs(opt.jac).max() < 0.01
    return pre @ opt.x


def surfaces(d, h, z, split):
    raw, here, geo, vital, _ = context(d, h, z)
    pool, _ = variants(z)
    r = z["r"]
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    alive = z["live"].reshape(-1, 2, 5).sum(2)
    dead = (z["died"] <= 128).reshape(-1, 2, 5).sum(2)
    winner = d.win.to_numpy(float)
    u, v = np.indices((6, 6))

    def terms(n, m, t, c):
        return np.stack(
            np.broadcast_arrays(
                3 * (c - t), c + t, 4 * (c / m - t / n), 2 * ((c == m).astype(float) - (t == n)), (c - t) * (n == m)
            ),
            axis=-1,
        )

    grid = terms(alive[:, 0, None, None], alive[:, 1, None, None], u, v)
    truth = terms(*alive.T, *dead.T)
    np.testing.assert_allclose(truth, grid[np.arange(len(r)), *dead.T])
    direct = np.full(len(r), np.nan)
    logit = np.full_like(direct, np.nan)
    bias = np.zeros_like(truth, dtype=float)
    for step, (aa, bb) in enumerate(groups):
        a, b = aa[r], bb[r]
        if not b.any():
            continue
        train = raw[aa]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        co = fit(intercept((train - mu) / sd), winner[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ co
        base = intercept(np.c_[prior, 0.45 * standard(here, a), 0.55 * standard(geo, a), 0.35 * standard(vital, a)])
        beta = fit(base[a], winner[r[a]], 140, prior[a])
        x = np.c_[base, 0.2 * standard(pool["focal"], a), 0.2 * standard(pool["away"], a)]
        eta = prior + base @ beta
        assert np.isnan(direct[b]).all()
        direct[b] = expit(eta[b] + x[b] @ solution(x[a], winner[r[a]], beta, eta[a]))
        delta = solution(np.c_[x[a], truth[a]], winner[r[a]], beta, eta[a])
        width = x.shape[1]
        bias[b] = delta[width:]
        logit[b] = eta[b] + x[b] @ delta[:width]
        if step % 15 == 0:
            print(step, flush=True)
    assert np.array_equal(np.isfinite(direct), use)
    panel = expit(logit[:, None, None] + (bias[:, None, None] * grid).sum(-1))
    killed_t = u == alive[:, 0, None, None]
    killed_c = v == alive[:, 1, None, None]
    forced = np.where(killed_t ^ killed_c, killed_c, panel)
    return use, direct[use], panel[use], forced[use]


def pmf(p):
    q = np.ones((len(p), 1))
    for x in p.T:
        q = np.pad(q * (1 - x[:, None]), ((0, 0), (0, 1))) + np.pad(q * x[:, None], ((0, 0), (1, 0)))
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-8)
    return q


def build(split):
    d, h = development()[:2]
    z = read()
    use, direct, panel, forced = surfaces(d, h, z, split)
    r = z["r"][use]
    tick = z["tick"][use]
    live = z["live"][use]

    def load(k):
        with np.load(OUT / f"{k}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["tick"], tick)
            return dict(f)

    other = load("estuaryvalue-" + split)
    out = dict(direct=direct, roster=other["0"], pooled=other["direct"])
    models = {"linear": load("deltarisk-" + split)["cover"][:, :, 0]}
    for name, keys in [
        ("estuarynet", ["mechanics", "solo", "rotate"]),
        ("fordnet", ["press", "wrong", "reverse", "pooledge", "quiet"]),
        ("fordpath", ["chain", "given", "swap", "pure"]),
    ]:
        for key in keys:
            f = load(f"{name}-{split}-{key}")
            models[key] = f["player224"][:, :, 0]
            if key == "press":
                out["net"] = f["win224"]
            if key in ["chain", "press"]:
                models[key + "96"] = f["player96"][:, :, 0]
    models["mean"] = (models["press"] + models["chain"] + models["mechanics"]) / 3
    if split == "strict":
        g = load("fordhelp")
        for k in ["hybrid", "pair", "full"]:
            out[k] = np.where(z["j"] < 5, g[k], 1 - g[k])
        np.testing.assert_allclose(g["split"], np.where(z["j"] < 5, direct, 1 - direct), atol=2e-5)
    for k, p in models.items():
        p = p.astype(float) * live
        assert np.all((p >= 0) & (p <= 1))
        q = pmf(p[:, :5])[:, :, None] * pmf(p[:, 5:])[:, None]
        out[k] = (panel * q).sum((1, 2))
        if k == "press":
            out["force"] = (forced * q).sum((1, 2))
            out["point"] = expit(((np.log(panel.clip(1e-14, 1)) - np.log((1 - panel).clip(1e-14, 1))) * q).sum((1, 2)))
    assert all(np.isfinite(a).all() for a in out.values())
    np.savez(OUT / f"fordvalue-{split}-local.npz", r=r, tick=tick, **out)


def score():
    rows = []
    d = development()[0]
    z = read()
    for split in SPLITS:
        with np.load(OUT / f"fordvalue-{split}-local.npz") as f:
            values = dict(f)
        r = values.pop("r")
        tick = values.pop("tick")
        frame = d.iloc[r]
        ids = np.arange(len(r))
        firsts = first(r >= 0, r, tick)
        scopes = dict(all=ids, first=firsts)
        if split == "strict":
            scopes.update(
                later=np.setdiff1d(ids, firsts), equal=ids[z["live"][:, :5].sum(1) == z["live"][:, 5:].sum(1)]
            )
        for scope, i in scopes.items():
            sample = frame.iloc[i]
            w = weights(sample)
            y = sample.win.to_numpy(float)
            loss = {k: (v[i] - y) ** 2 for k, v in values.items()}
            for ref, key in [(k, "press") for k in loss if k != "press"] + [
                ("direct", k) for k in ["mean", "mechanics", "chain", "pure", "linear", "force"]
            ]:
                diff = loss[ref] - loss[key]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=len(i),
                        ref=ref,
                        model=key,
                        base=w @ loss[ref],
                        score=w @ loss[key],
                        gain=w @ diff,
                        forecast=w @ values[key][i],
                        observed=w @ y,
                        **compare(sample, diff, w),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "fordvalue.csv", index=False, float_format="%.9f")
    print(tab.loc[(tab.ref == "direct") & (tab.model == "press")].to_string(index=False))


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
