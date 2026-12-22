"""Titanite. Conditional logit for a named pickup in development.

Fit one common utility per active T against a fixed no-pickup score.
Compare different location features and a hard nearest T assignment.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from titanitefire16 import OUT, SPLIT, brier, geom, masks, path, read, record, setup

FILE = OUT / "titanitebase-review-local.npz"


def fit(x, y, active, tr, te):
    v = x[tr][active[tr]]
    x = ((x - v.mean(0)) / v.std(0).clip(0.06)).clip(-4, 4)
    x = np.concatenate([x, np.ones_like(x[..., :1])], -1)
    a = x[tr]
    truth = y[tr]

    def predict(w, v, m):
        z = np.where(m, v @ w, -1.0e4)
        return softmax(np.pad(z, ((0, 0), (0, 1))), axis=1)

    def loss(w):
        p = predict(w, a, active[tr])
        chance = (p[:, :5] * truth).sum(1) + p[:, 5] * (1 - truth.sum(1))
        cost = -np.log(chance.clip(1.0e-100)).sum() + 2 * (w[:-1] @ w[:-1])
        grad = ((p[:, :5] - truth)[..., None] * a).sum((0, 1)) + np.r_[4 * w[:-1], 0.0]
        return cost, grad

    sol = minimize(loss, np.zeros(a.shape[-1]), jac=True, method="L-BFGS-B", options={"ftol": 1.0e-10, "maxiter": 300})
    assert sol.success, sol.message
    return predict(sol.x, x[te], active[te])[:, :5]


def main():
    z, b, u, fr, _ = setup()
    o = read()
    active = o["live"][:, :5]
    y = o["y"][..., 0]
    x = geom(o, "race")[:, 0].astype(float)
    near = np.where(active, x[..., 1], -1).argmax(1)
    first = masks(o)["first"]
    for m in [first, first & (active.sum(1) > 1), np.ones(len(y), bool)]:
        print("rounds, pickups, nearest right", m.sum(), y[m].sum(), y[m, near[m]].sum())
    arrays = dict(full=x, static=geom(o, "static")[:, 0].astype(float), distance=x[..., :4], nav=x[..., :10])
    rows = []
    saved = {}
    for s in SPLIT:

        def score(p):
            d = p - y
            return dict(who=brier(d), any=d.sum(1) ** 2)

        estimates = {}
        for k, a in arrays.items():
            p = np.zeros(y.shape)
            train, test = z[s][..., o["u"]]
            assert (test.sum(0) == 1).all()
            for tr, te in zip(train, test, strict=True):
                p[te] = fit(a, y, active, tr, te)
            estimates[k] = score(p)
            if k == "full":
                saved[s] = p
                estimates["nearest"] = dict(who=brier(np.eye(5)[near] * p.sum(1, keepdims=True) - y))
        with np.load(path("fire")) as f:
            np.testing.assert_array_equal(f["u"], o["u"])
            race = f[s + "_race"][..., 0].astype(float) / 65535
            estimates["race"] = score(race)
            v = race * (saved[s].sum(1, keepdims=True) / race.sum(1, keepdims=True).clip(1.0e-15))
            estimates["race_share"] = score(np.where(race.sum(1, keepdims=True) > 0, v, saved[s]))
        record(rows, s, fr.iloc[o["h"]], masks(o), estimates.pop("full"), estimates)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "titanitebase.csv", index=False, float_format="%.10f")
    np.savez_compressed(FILE, u=o["u"], **saved)
    print(df.query("split=='strict' and scope=='first' and task=='who'").to_string(index=False))


if __name__ == "__main__":
    main()
