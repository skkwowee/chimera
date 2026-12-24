"""Freeze the eight-second target. Refit event probabilities, value and direct baselines."""

import numpy as np
from crocoiteeuclasebraidgrid16 import data, expit, fit, folds, read, risk, weave
from crocoiteeuclasebraidgrid16 import store as braid
from crocoiteeuclaseweavedata16 import OUT, events


def store(k):
    return OUT / ("crocoiteeuclasefilament" + k + "-local.npz")


def labels(h):
    r = h["r"]
    rr, t, a, v, g, kind, _ = events()
    ids = np.flatnonzero((kind == 1) & (v >= 0) & (v < 10))
    keys = rr * 10**7 + t
    ids = ids[np.argsort(keys[ids])]
    bank = keys[ids]
    start = r.astype(np.int64) * 10**7 + h["tick"]
    loc = np.searchsorted(bank, start, "right")
    at = ids[loc.clip(max=len(ids) - 1)]
    np.testing.assert_array_equal((np.r_[bank, 10**17][loc] - start).clip(max=9999), h["dt"])
    tied = np.searchsorted(bank, start + h["dt"], "right") > loc + 1
    valid = ~tied & (g[at] == 1) & (a[at] >= 0) & (a[at] < 10) & (a[at] // 5 != v[at] // 5)
    side = a[at] < 5

    yes = (h["dt"] <= 512) & valid
    return yes, side, a[at], v[at]


def estimate(x, h, yes, side, w, te, n):
    def prob(y, keep):
        ww = w[:, keep].copy()
        ww *= 500 / ww.sum(1, keepdims=True)
        c = fit(x[keep], y[keep], ww, 10)[te[:n]]
        return expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))

    p = prob(yes, h["r"] >= 0)
    t = prob(side, yes)
    block = np.c_[yes & side, yes & ~side]
    c = fit(np.c_[x, block], h["win"], w, 3)[te[:n]]
    off = c[:, 0] + (c[:, 1:-2] * x[:n]).sum(1)
    price = expit(off[:, None] + np.c_[np.zeros(n), c[:, -2:]])
    a = fit(x, h["win"], w, 3)[te[:n]]
    direct = expit(a[:, 0] + (a[:, 1:] * x[:n]).sum(1))
    return np.c_[1 - p, p * t, p * (1 - t)], price, direct


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    r = h["r"]
    n = int(h["size"])
    yes, side, a, v = labels(h)
    out = dict(state=np.where(yes, 2 - side.astype(int), 0)[:n], a=a[:n], v=v[:n], dt=h["dt"][:n])
    ref = read("long", braid)
    for name, x in risk(h, z):
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            mass, price, direct = estimate(x, h, yes, side, w, te, n)
            if name == "now":
                np.testing.assert_allclose((mass * price).sum(1), ref[k + "8side"], atol=1e-6)
            out[k + name + "mass"] = mass
            out[k + name + "price"] = price
            out[k + name + "direct"] = direct
        print(name, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
