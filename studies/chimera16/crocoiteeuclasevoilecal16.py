"""Nested series refits to calibrate null mass and conditional attribution separately."""

import numpy as np
from crocoiteeuclasevoilerace16 import data, designs, fit, folds, read, spool, store
from scipy.optimize import minimize
from scipy.special import expit, logit


def adjust(q, h, p):
    mass = np.bincount(h, q).clip(1e-9, 1 - 1e-9)
    event = expit(p[0] + p[1] * logit(mass))
    w = (q / mass[h]) ** p[2]
    return event[h] * w / np.bincount(h, w)[h]


def main():
    b, d, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    x = dict(designs(g))["now"]
    ix = g["ix"]
    h = g["h"]
    r = o["r"][ix]
    series = d.series.to_numpy()[r]
    inner = (
        np.random.default_rng(2509).permutation(len(np.unique(series)))[np.unique(series, return_inverse=True)[1]] % 3
    )
    y = z["y"][:, 2]
    none = 1 - np.bincount(h, y)
    ref = np.array([0.0, 1.0, 1.0])
    out = {}
    for k, tr, te in folds(b, o["src"][ix]):
        raw = z[k + "now"][:, 2]
        q = raw.copy()
        params = []
        for fold, mask in enumerate(tr):
            if not np.any(te == fold):
                continue
            assert not (mask & (te == fold)).any()
            train = mask[None, :] & (np.arange(3)[:, None] != inner)
            pred = fit(x, y, h, r, train, inner)

            def loss(p, pred=pred, mask=mask):
                a = adjust(pred, h, p)
                ll = np.bincount(h, y * np.log(a)) + none * np.log((1 - np.bincount(h, a)).clip(1e-12))
                return -ll[mask].sum() + 2 * np.sum((p - ref) ** 2)

            res = minimize(loss, ref, bounds=[(-3, 3), (0.2, 2), (0.2, 2)])
            assert res.success
            params.append(res.x)
            pick = te[h] == fold
            q[pick] = adjust(raw, h, res.x)[pick]
        print(k, np.mean(params, axis=0), flush=True)
        out[k + "nested"] = q
        out[k + "raw"] = raw
        out[k + "soft"] = adjust(raw, h, [0, 1, 0.75])
    np.savez(store("cal"), **out)


if __name__ == "__main__":
    main()
