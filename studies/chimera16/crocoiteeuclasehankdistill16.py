"""Which training-fold functions of direct confidence reproduce the eight-second correction?"""

import numpy as np
from crocoiteeuclasefilamentfit16 import OUT, data, expit, fit, folds, labels, read, weave
from crocoiteeuclasefilamentfit16 import store as filament


def store(k):
    return OUT / ("crocoiteeuclasehank" + k + "-local.npz")


def project(w, p, z, delta):
    # Projection trained within each outer fit. No held-out outcomes enter the target.
    q = p * (1 - p)
    x = np.c_[np.ones(len(p)), p, q, q * p, np.abs(p[:, None] - np.arange(0.1, 1, 0.1))]
    yield "scalar", x @ solve(x, w, delta)
    for tag, v in [("clock", z[:, 9:11]), ("reach", z[:, -8:]), ("roster", z[:, :9]), ("all", z)]:
        a = np.c_[x, v, q[:, None] * v, ((p - 0.5) * q)[:, None] * v]
        yield tag, a @ solve(a, w, delta)


def solve(x, w, y):
    xt = x.T * w
    return np.linalg.solve(xt @ x + 0.005 * np.eye(x.shape[1]), xt @ y)


def main():
    b, *_ = data()
    h = read("data", weave)
    f = read("fit", filament)
    x = h["rich"]
    r = h["r"]
    n = int(h["size"])
    yes, t, *_ = labels(h)
    out = {}
    for k, tr, te in folds(b, h["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)

        def train(y, mask, w=w):
            m = w[:, mask].copy()
            m *= 500 / m.sum(1, keepdims=True)
            return fit(x[mask], y[mask], m, 10)

        inc = train(yes, r >= 0)
        side = train(t, yes)
        direct = fit(x, h["win"], w, 3)
        price = fit(np.c_[x, yes & t, yes & ~t], h["win"], w, 3)
        for j, weight in enumerate(w):
            test = np.flatnonzero(te[:n] == j)
            if not len(test):
                continue
            assert not weight[test].any()
            p = expit(direct[j, 0] + x @ direct[j, 1:])
            a = expit(inc[j, 0] + x @ inc[j, 1:])
            c = expit(side[j, 0] + x @ side[j, 1:])
            off = price[j, 0] + x @ price[j, 1:-2]
            v = expit(off[:, None] + np.r_[0.0, price[j, -2:]])
            mass = np.c_[1 - a, a * c, a * (1 - c)]
            delta = (mass * v).sum(1) - p
            np.testing.assert_allclose(p[test], f[k + "basedirect"][test], atol=1e-6)
            np.testing.assert_allclose(mass[test], f[k + "basemass"][test], atol=1e-6)
            for name, y in [("full", delta), *project(weight, p, x, delta)]:
                out.setdefault(k + name, np.full(n, np.nan))[test] = y[test]
            # Direct temperature refit on training outcomes as a separate control.
            xx = np.c_[np.ones(len(p)), x @ direct[j, 1:] + direct[j, 0]]
            coef = np.array([0.0, 1.0])
            for _ in range(12):
                a = expit(xx @ coef)
                coef -= np.linalg.solve((xx.T * (weight * a * (1 - a))) @ xx, xx.T @ (weight * (a - h["win"])))
            out.setdefault(k + "temp", np.full(n, np.nan))[test] = (expit(xx @ coef) - p)[test]
        print(k, flush=True)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(store("distill"), **out)


if __name__ == "__main__":
    main()
