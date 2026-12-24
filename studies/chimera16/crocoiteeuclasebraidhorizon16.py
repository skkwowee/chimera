"""Disentangle first-kill side and survival time. Keep identical direct model and landmark rows."""

import numpy as np
from crocoiteeuclasebraidgrid16 import data, deaths, expit, fit, folds, read, risk, store, weave


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    x = dict(risk(h, z))["now"]
    r = h["r"]
    n = int(h["size"])
    ix = np.flatnonzero(h["yes"])
    dt = np.full(len(r), 9999)
    dt[ix] = deaths(h, ix, h["actor"][ix])
    grid = read("grid", store)
    out = {}
    for horizon in [64, 128, 192, 256]:
        yes = h["yes"] & (h["dt"] <= horizon)
        if horizon > 128:
            from crocoiteeuclaseweavedata16 import events

            rr, t, a, v, g, kind, _ = events()
            ids = np.flatnonzero((kind == 1) & (v >= 0) & (v < 10))
            keys = rr * 10**7 + t
            ids = ids[np.argsort(keys[ids])]
            bank = keys[ids]
            start = r.astype(np.int64) * 10**7 + h["tick"]
            loc = np.searchsorted(bank, start, "right")
            at = ids[loc.clip(max=len(ids) - 1)]
            tied = np.searchsorted(bank, start + h["dt"], "right") > loc + 1
            yes = (h["dt"] <= horizon) & ~tied & (g[at] == 1) & (a[at] >= 0) & (a[at] < 10) & (a[at] // 5 != v[at] // 5)
            np.testing.assert_array_equal(yes & (h["dt"] <= 128), h["yes"])
            ix = np.flatnonzero(yes)
            actor = a[at]
            dt[ix] = deaths(h, ix, actor[ix])
        else:
            actor = h["actor"]
        assert (dt[yes] > h["dt"][yes]).all()
        side = actor < 5
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)

            def prob(y, keep, w=w, te=te):
                ww = w[:, keep].copy()
                ww *= 500 / ww.sum(1, keepdims=True)
                c = fit(x[keep], y[keep], ww, 10)[te[:n]]
                return expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))

            p = prob(yes, r >= 0)
            t = prob(side, yes)
            for label, end in [("plain", None), ("clock", horizon), ("second", h["dt"] + 64), ("two", h["dt"] + 128)]:
                state = np.where(yes, 1 + (~side), 0)
                if end is None:
                    mass = np.c_[1 - p, p * t, p * (1 - t)]
                else:
                    live = dt > end
                    state += 2 * (live & yes)
                    a1 = prob(live, yes & side)
                    c1 = prob(live, yes & ~side)
                    mass = np.c_[1 - p, p * t * (1 - a1), p * (1 - t) * (1 - c1), p * t * a1, p * (1 - t) * c1]
                count = mass.shape[1]
                block = np.eye(count)[state, 1:]
                coeff = fit(np.c_[x, block], h["win"], w, 3)[te[:n]]
                off = coeff[:, 0] + (coeff[:, 1 : 1 + x.shape[1]] * x[:n]).sum(1)
                price = expit(off[:, None] + np.c_[np.zeros(n), coeff[:, 1 + x.shape[1] :]])
                if horizon == 128 and label == "clock":
                    np.testing.assert_allclose(mass, grid[k + "now"], atol=1e-6)
                    np.testing.assert_allclose(price, grid[k + "price"], atol=1e-6)
                out[k + str(horizon) + label] = (price * mass).sum(1)
            print(horizon, k, flush=True)
    np.savez(store("horizon"), **out)


if __name__ == "__main__":
    main()
