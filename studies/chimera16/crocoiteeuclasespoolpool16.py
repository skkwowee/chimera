"""Compare local and scheduled training on identical columns. Preserve round weights in each source."""

import numpy as np
from crocoiteeuclasespooltrain16 import data, expit, fit, folds, read, risk, store, weave


def main():
    b, *_ = data()
    o = read("data", store)
    h = read("data", weave)
    f = read("field", store)
    grid = dict(risk(h, read("features", weave)))
    ref = read("apply", store)
    n = int(h["size"])
    wv = read("race", weave)
    out = {}
    for (k, tr, te), (p, other, test) in zip(folds(b, o["src"]), folds(b, h["src"]), strict=True):
        assert p == k
        local = tr / np.bincount(o["r"])[o["r"]]
        reg = other / np.bincount(h["r"])[h["r"]]
        local *= 500 / local.sum(1, keepdims=True)
        reg *= 500 / reg.sum(1, keepdims=True)
        for tag in ["base", "now"]:
            x = f[tag]
            a = grid[tag]

            def emit(name, w, x=x, a=a, k=k, tag=tag, te=te, test=test):
                out[k + tag + name] = expit(w[te, 0] + (x * w[te, 1:]).sum(1))
                out[k + tag + name + "grid"] = expit(w[test[:n], 0] + (a[:n] * w[test[:n], 1:]).sum(1))

            emit("local", fit(x, o["win"], local, 3))
            emit("gridfit", fit(a, h["win"], reg, 3))
            np.testing.assert_allclose(out[k + tag + "gridfit"], ref[k + tag + "direct"], atol=1e-6)
            np.testing.assert_allclose(out[k + tag + "gridfitgrid"], wv[k + tag + "win"], atol=1e-6)
            for name, weight in [("quarter", 0.25), ("half", 0.5)]:
                coef = fit(
                    np.vstack([x, a]), np.r_[o["win"], h["win"]], np.hstack([local * weight, reg * (1 - weight)]), 3
                )
                emit(name, coef)
        # Give kill observations a separate intercept and decaying alignment effect.
        x = f["now"]
        a = grid["now"]
        e = np.c_[np.ones(len(x)), o["lag"] / 64, x[:, -8:] * (1 - o["lag"][:, None] / 64)]
        x = np.c_[x, e]
        a = np.c_[a, np.zeros((len(a), e.shape[1]))]
        coef = fit(np.vstack([x, a]), np.r_[o["win"], h["win"]], np.hstack([local * 0.25, reg * 0.75]), 3)
        emit("time", coef, x, a)
        print(k, flush=True)
    np.savez(store("pool"), **out)


if __name__ == "__main__":
    main()
