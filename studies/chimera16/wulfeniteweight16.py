"""Wulfenite. Can a few long sprays dominate round prices?
Vary training weights only. Keep the standardizer, regularization,
four-seed casualty forecasts and evaluation readings fixed. Round
and episode sizes use training data only. Sparse fits use the first
eligible miss per occupied one-second bin. No held thinning for All.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import FILE, development, estimate, forms, g, law, load, m, masks, read, roster
from scipy.optimize import minimize
from seranditescore16 import e


def weights(z):
    r, t = z["r"], z["t"]

    def count(id):
        _, ix, n = np.unique(id, return_inverse=True, return_counts=True)
        return n[ix]

    one = e.first_crossing(z, np.ones(len(t)), 0)
    bin_id = r.astype(np.int64) * 10**7 + t // 64
    order = np.lexsort((z["u"], t, r))
    unique = order[np.unique(bin_id[order], return_index=True)[1]]
    first = np.zeros(len(t))
    first[one] = 1
    sparse = np.zeros(len(t))
    sparse[unique] = 1
    return dict(
        all=np.ones(len(t)),
        round=1 / count(r),
        root=1 / np.sqrt(count(r)),
        bin=1 / count(bin_id),
        first=first,
        sparse=sparse,
    )


def logistic(x, y, w):
    w = w / w.mean()

    def value(b):
        q = x @ b
        pen = b.copy()
        pen[0] = 0
        loss = w @ (np.logaddexp(0, q) - y * q) + 60 * (pen @ pen)
        grad = x.T @ (w * (m.expit(q) - y)) + 120 * pen
        return loss, grad

    opt = minimize(value, np.zeros(x.shape[1]), method="BFGS", jac=True, options=dict(gtol=1e-5, maxiter=100))
    assert np.max(np.abs(opt.jac)) < 0.02
    return opt.x


def predict(z, cv, x, delta, mass):
    arms = weights(z)
    out = {k: np.zeros(len(x)) for k in arms}
    y = z["win"].astype(float)
    for tr, te in zip(*cv, strict=True):
        tx, st = m.transform(x, tr)
        train = np.c_[tx, delta[tr] * 4]
        test = st(x[te])
        for k, w in arms.items():
            coef = logistic(train, y[tr], w[tr])
            q = m.expit((test @ coef[:-1])[:, None] + 4 * np.arange(-5, 6) * coef[-1])
            out[k][te] = (mass[te] * q).sum(1)
    out["blend"] = (out["all"] + out["root"]) / 2
    return out


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    rows = []
    scopes = masks(z, w, us, them)
    scopes.update(sparse=np.flatnonzero(weights(z)["sparse"]))
    i, j = np.indices((6, 6)).reshape(2, -1)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_none"], z) @ np.eye(11)[j - i + 5]
        pred = predict(z, cv, x, b - a, mass)
        np.testing.assert_allclose(pred["all"], (estimate(z, cv, x, b - a) * mass).sum(1), atol=2e-5)
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in scopes.items():
            for k in loss:
                if k != "all":
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, "all_vs_" + k, ["win"], loss["all"][ix], loss[k][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "wulfeniteweight.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
