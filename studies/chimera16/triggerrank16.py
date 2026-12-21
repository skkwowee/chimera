"""Forecast the first gun-death pair jointly with time from one cutoff.
The same ranker is also fit without time. Fit deviations for each window
around the training-fold pooled weights. Marginalize with predicted time.
Realized window is scored only as a diagnostic on event clocks.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepick16 import sides
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import softmax
from triggergrid16 import bins, read_grid
from volleyfirst16 import folds
from volleygrid16 import read


def fit(x, v, y, prior=None):
    n, m, f = x.shape
    sizes = v.sum(1)
    u = np.repeat(np.arange(n), sizes)
    assert (sizes > 0).all() and not y[~v].any()
    idx = np.r_[0, sizes.cumsum()[:-1]]
    flat = x[v].astype(float)
    flat -= (np.add.reduceat(flat, idx, axis=0) / sizes[:, None])[u]
    moment = flat / np.sqrt(sizes[u, None])
    lam = 2 if prior is None else 18
    change = np.linalg.inv(np.linalg.cholesky(moment.T @ moment + lam * np.eye(f))).T
    target = y[v] @ flat
    if prior is None:
        prior = np.zeros(f)

    def objective(w):
        delta = change @ w
        beta = prior + delta
        raw = flat @ beta
        mx = np.maximum.reduceat(raw, idx)
        exp = np.exp(raw - mx[u])
        den = np.add.reduceat(exp, idx)
        loss = (np.log(den) + mx).sum() - target @ beta + 0.5 * lam * (delta @ delta)
        grad = (exp / den[u]) @ flat - target + lam * delta
        return loss, grad @ change

    res = minimize(objective, np.zeros(f), method="L-BFGS-B", jac=True, options=dict(ftol=1e-9, maxiter=90, gtol=1e-5))
    assert abs(res.jac).max() < 0.01, (res.message, abs(res.jac).max())
    return prior + change @ res.x


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    g = read_grid()
    y = sum(sides(t["edge"]))
    hit = t["k"] >= 0
    interval = bins(t)
    np.testing.assert_array_equal(interval < 4, hit)
    v = g["valid"]
    np.testing.assert_array_equal(r, g["r"])
    blocks = [g[k] for k in ("base", "contact", "timing")]
    for name, key in [("path", "x"), ("team", "x"), ("cue", "ray")]:
        with np.load(OUT / f"trigger{name}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            blocks.append(f[key])
    x = np.concatenate(blocks, axis=2).astype("f")
    assert np.isfinite(x).all()
    print(x.shape, flush=True)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        use, groups = folds(d, r, n, split)
        p = np.zeros_like(y, dtype=float)
        q = np.zeros((len(y), 4, 25))
        for it, (a, b) in enumerate(groups):
            assert not (a & b).any() and not p[b].any()
            tr = a & hit
            beta = fit(x[tr], v[tr], y[tr])
            coeff = [beta]
            for k in range(4):
                tr = a & (interval == k)
                coeff.append(fit(x[tr], v[tr], y[tr], beta))
            out = softmax(np.where(v[b, :, None], x[b] @ np.stack(coeff).T, -np.inf), axis=1)
            p[b] = out[:, :, 0]
            q[b] = out[:, :, 1:].transpose(0, 2, 1)
            if it % 15 == 0:
                print(split, it, flush=True)
        np.testing.assert_allclose(q[use].sum(2), 1)
        np.savez(OUT / f"triggerrank-{split}-local.npz", r=r[use], flat=p[use], bytime=q[use])
        with np.load(OUT / f"reticledir-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            old = sum(sides(f["full"][:, :50]))
            old /= old.sum(1, keepdims=True)
        with np.load(OUT / f"triggertime-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            w = f["full"][:, :4]
            w /= w.sum(1, keepdims=True)
        sel = use & hit
        valid = hit[use]
        frame = d.iloc[r[sel]]
        bank = dict(
            old=old[valid],
            flat=p[sel],
            timed=(q[use] * w[:, :, None]).sum(1)[valid],
            reverse=(q[use] * w[:, ::-1, None]).sum(1)[valid],
            diagnostic=q[sel, interval[sel]],
        )
        wt = np.ones(len(frame)) / len(frame)
        loss = {key: ((v0 - y[sel]) ** 2).sum(1) for key, v0 in bank.items()}
        for model, ref in [
            ("flat", "old"),
            ("timed", "old"),
            ("timed", "flat"),
            ("timed", "reverse"),
            ("diagnostic", "flat"),
        ]:
            gain = loss[ref] - loss[model]
            rows.append(
                dict(
                    split=split,
                    model=model,
                    ref=ref,
                    n=len(frame),
                    base=wt @ loss[ref],
                    brier=wt @ loss[model],
                    gain=wt @ gain,
                    **compare(frame, gain, wt),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "triggerrank.csv", index=False)
    print(df.iloc[:, :7].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
