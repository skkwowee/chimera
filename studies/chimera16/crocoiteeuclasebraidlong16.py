"""How long should the model look ahead? Separate first firearm death timing and side."""

import numpy as np
from crocoiteeuclasebraidgrid16 import data, expit, fit, folds, read, risk, store, weave
from crocoiteeuclaseweavedata16 import events


def main():
    b, *_ = data()
    h = read("data", weave)
    x = dict(risk(h, read("features", weave)))["now"]
    r = h["r"]
    n = int(h["size"])
    ref = read("horizon", store)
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
    out = {}
    for sec in [4, 5, 6, 8, 12, 20, 40]:
        yes = (h["dt"] <= 64 * sec) & valid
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
            for label, block, mass in [
                ("time", yes[:, None], np.c_[1 - p, p]),
                ("side", np.c_[yes & side, yes & ~side], np.c_[1 - p, p * t, p * (1 - t)]),
            ]:
                c = fit(np.c_[x, block], h["win"], w, 3)[te[:n]]
                off = c[:, 0] + (c[:, 1 : 1 + x.shape[1]] * x[:n]).sum(1)
                price = expit(off[:, None] + np.c_[np.zeros(n), c[:, 1 + x.shape[1] :]])
                val = (price * mass).sum(1)
                if sec == 4 and label == "side":
                    np.testing.assert_allclose(val, ref[k + "256plain"], atol=1e-6)
                out[k + str(sec) + label] = val
        print(sec, yes.sum(), flush=True)
    np.savez(store("long"), **out)


if __name__ == "__main__":
    main()
