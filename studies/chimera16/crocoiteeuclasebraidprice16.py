"""Marginalize a surviving return, any return or loss of a victim ally into T round value."""

import numpy as np
from crocoiteeuclasebraidparts16 import data, folds, read, spool, store
from crocoiteeuclasehingeduel16 import fit
from scipy.special import expit


def main():
    b, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    h = read("data", store)
    p = read("parts", store)
    i = f["i"]
    r = o["r"]
    ix = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    np.testing.assert_array_equal(i[ix], np.arange(len(r)))
    sign = np.where(o["v"] >= 5, 1.0, -1.0)

    def total(z):
        return np.add.reduceat(z.astype(float), ix)

    def peak(z):
        return np.maximum.reduceat(z, ix, axis=0)

    out = {}
    for k, tr, te in folds(b, o["src"]):
        np.testing.assert_array_equal(te[i], next(t for key, _, t in folds(b, o["src"][i]) if key == k))
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)

        def train(x, w=w, te=te):
            coef = fit(x, o["win"], w, 3)[te]
            return coef

        def direct(x):
            c = train(x)
            return expit(c[:, 0] + (c[:, 1:] * x).sum(1))

        for base in ["now", "base"]:
            x = f[base]
            tag = k + base
            out[tag + "direct"] = direct(x)
            out[tag + "side"] = direct(np.c_[x, sign])
            out[tag + "pressure"] = direct(np.c_[x, sign, sign[:, None] * peak(h["cover"])])
            for name, y in [("reply", f["reply"]), ("safe", h["safe"]), ("lost", h["lost"])]:
                truth = total(y)
                if name != "lost":
                    assert truth.max() == 1
                side = -sign if name == "lost" else sign
                z = np.c_[x, sign]
                c = train(np.c_[z, side * truth])
                off = c[:, 0] + (c[:, 1:-1] * z).sum(1)
                delta = c[:, -1] * side
                for feature in ["pair", "cover", "both", "clear", "static"]:
                    prob = total(p[k + feature + name])
                    if name == "lost":
                        # Linear interpolation between adjacent integer losses.
                        low = np.floor(prob)
                    else:
                        prob = prob.clip(0, 1)
                        low = np.zeros_like(prob)
                    frac = prob - low
                    out[tag + feature + name] = (
                        expit(off + delta * low) * (1 - frac) + expit(off + delta * (low + 1)) * frac
                    )
        print(k, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
