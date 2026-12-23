"""Nested calibration and a fixed-marginal dependence test."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitecontestinner16 import FILE as INNER
from crocoitecontestinner16 import TEN, development, g, sample
from crocoiteonairpair16 import OUT, score, units
from scipy.special import expit, logit

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoitecontestjoint-counts-local.npz"


def counts(p):
    q = np.ones((len(p), 1))
    for x in p.T:
        zero = np.zeros((len(p), 1))
        q = np.c_[q * (1 - x[:, None]), zero] + np.c_[zero, q * x[:, None]]
    return q


def fit(x, y, train):
    beta = np.zeros(x.shape[1])
    pen = np.eye(len(beta)) * 2
    xt = x[train]
    for _ in range(10):
        p = expit(xt @ beta)
        diff = np.linalg.solve((xt.T * (p * (1 - p))) @ xt + pen, xt.T @ (y[train] - p) - pen @ beta)
        beta += diff
        if abs(diff).max() < 1e-7:
            break
    return expit(x @ beta).clip(1e-6, 1 - 1e-6)


def four(p, q, theta):
    b = 1 + (theta - 1) * (p + q)
    joint = 2 * theta * p * q / (b + np.sqrt((b * b - 4 * (theta - 1) * theta * p * q).clip(0)))
    return np.c_[1 - p - q + joint, p - joint, q - joint, joint]


def law(t, c, table):
    def nonzero(x):
        v = x.copy()
        v[:, 0] = 0
        return v / v.sum(1, keepdims=True).clip(1e-15)

    left, right = nonzero(t), nonzero(c)
    joint = table[:, 3, None, None] * left[:, :, None] * right[:, None, :]
    joint[:, :, 0] += left * table[:, 1, None]
    joint[:, 0, :] += right * table[:, 2, None]
    joint[:, 0, 0] = table[:, 0]
    np.testing.assert_allclose(joint.sum((1, 2)), 1.0, atol=1e-7)
    assert joint.min() > -1e-7
    return joint


def margin(joint):
    return np.column_stack([np.trace(joint, offset=k, axis1=1, axis2=2) for k in range(-5, 6)])


def packed(q, v, p, n):
    out = np.zeros((n, 10))
    out[q, v] = p
    return out


def evaluate(rows, d, plan, split, bank, actual):
    t, c = actual.T
    target = np.eye(4)[(t > 0).astype(int) + 2 * (c > 0)]
    delta = np.eye(11)[5 + c - t]
    err = {}
    desc = {}
    for name, law0 in bank.items():
        p = 1 - law0[:, 0, :].sum(1)
        q = 1 - law0[:, :, 0].sum(1)
        joint = law0[:, 1:, 1:].sum((1, 2))
        cell = np.c_[law0[:, 0, 0], p - joint, q - joint, joint]
        dr = margin(law0)
        pair = target[:, 3]
        residual = ((t > 0) - p) * ((c > 0) - q)
        drift = p * ((c > 0) - q) + q * ((t > 0) - p)
        np.testing.assert_allclose(pair - p * q, residual + drift, atol=1e-9)
        err[name] = np.c_[
            ((cell - target) ** 2).sum(1),
            (joint - pair) ** 2,
            ((dr - delta) ** 2).sum(1),
            ((dr - delta).cumsum(1) ** 2).sum(1),
            ((dr @ np.arange(-5, 6)) - (c - t)) ** 2,
        ]
        desc[name] = np.c_[joint, dr[:, 5], p, q, residual, drift]
    score(rows, d, plan, split, "brier", err, ["cell", "both", "margin", "rank", "mse"], "coupled")
    desc["truth"] = np.c_[target[:, 3], delta[:, 5], t > 0, c > 0, t * 0, t * 0]
    score(rows, d, plan, split, "rates", desc, ["both", "even", "t", "ct", "residual", "drift"], "truth")


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(TEN) as f, np.load(INNER) as inner:
        s, h, u, q, v, y = [f[k] for k in ("s", "h", "u", "q", "v", "y")]
        save = dict(s=s, h=h, u=u)
        for key in ("s", "h", "u", "q", "v", "y"):
            np.testing.assert_array_equal(f[key], inner[key])
        live = packed(q, v, np.ones(len(q)), len(s))
        truth = packed(q, v, y[:, 0], len(s))
        actual = np.c_[truth[:, :5].sum(1), truth[:, 5:].sum(1)].astype(int)
        save["actual"] = actual
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0, late=h == 32, intact=live.sum(1) == 10))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = inner[split]
            raw = f[split + "_full"][:, 0]
            bank = {k: np.zeros((len(s), 6, 6)) for k in ("raw", "player", "side", "coupled")}
            for b, (train, test) in enumerate(zip(tr[:, s], te[:, s], strict=True)):
                p = np.where(train[q], pred[b], raw)
                assert (p[(train | test)[q]] > 0).all()
                role = np.c_[v == u[q], v == z["i"][s[q]]].astype(float)
                l = logit(p.astype(float).clip(1e-6, 1 - 1e-6))
                x = np.c_[np.ones(len(q)), l, role, l[:, None] * role, h[q] / 32, v < 5]
                corrected = fit(x, y[:, 0], train[q])
                old = packed(q, v, p, len(s))[test]
                bank["raw"][test] = counts(old[:, :5])[:, :, None] * counts(old[:, 5:])[:, None, :]
                mat = packed(q, v, corrected, len(s))
                t, c = counts(mat[:, :5]), counts(mat[:, 5:])
                bank["player"][test] = t[test, :, None] * c[test, None, :]
                lp = logit(np.c_[1 - t[:, 0], 1 - c[:, 0]].clip(1e-6, 1 - 1e-6))
                side = np.c_[np.ones(len(s)), lp, h / 32, live[:, :5].sum(1), live[:, 5:].sum(1), u < 5]
                pa, pb = [fit(side, (actual[:, j] > 0).astype(float), train) for j in (0, 1)]
                bank["side"][test] = law(t[test], c[test], four(pa[test], pb[test], 1.0))
                lo, hi = -8.0, 8.0
                observed = (actual[train].min(1) > 0).mean()
                for _ in range(18):
                    mid = (lo + hi) / 2
                    if four(pa[train], pb[train], np.exp(mid))[:, 3].mean() < observed:
                        lo = mid
                    else:
                        hi = mid
                theta = np.exp((lo + hi) / 2)
                bank["coupled"][test] = law(t[test], c[test], four(pa[test], pb[test], theta))
                rows.append(dict(panel="odds", split=split, fold=b, ratio=theta, n=test.sum()))
            for axis in (1, 2):
                np.testing.assert_allclose(bank["coupled"].sum(axis), bank["side"].sum(axis), atol=1e-8)
            evaluate(rows, d, plan, split, bank, actual)
            for name, pm in bank.items():
                save[split + "_" + name] = pm.astype("f")
            print(split, "done", flush=True)
    np.savez(FILE, **save)
    pd.DataFrame(rows).to_csv(OUT / "crocoitecontestjoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
