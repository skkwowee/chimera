"""Predict the next scheduled change with per-target support and shifted history."""

import numpy as np
from crocoiteeuclasechallisbase16 import data, folds, read, store, weave
from crocoiteeuclasechallisdrift16 import expit, log, update


def main():
    b, *_ = data()
    a = read("data", weave)
    z = read("grid", store)
    f = read("edges", store)
    q = read("exchange", store)
    ref = read("shift", store)
    n = int(a["size"])
    r = a["r"]
    length = len(r)
    m = f["motion"][:length]
    now = np.c_[m, f["now"][:length]]
    opts = {"simple": now}
    for tag in ["now", "old", "swap"]:
        opts[tag] = np.c_[m, f[tag][:length], q[tag]]
    for tag in ["hurt", "actual", "other"]:
        opts[tag] = np.c_[opts["now"], q[tag]]
    out = {}
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        teacher = z[k + "teacher"]
        goal = np.where(z["ok"][:, 0], teacher[:, z["row"][:, 0]], a["win"])
        offset = log(teacher)
        base = log(ref[k + "direct"][:n, 0])
        for name, x in opts.items():
            for pen in [5, 25, 100]:
                coef = update(x, offset, goal, w, pen)[te[:n]]
                out[k + name + str(pen)] = expit(base + coef[:, 0] + (coef[:, 1:] * x[:n]).sum(1))
        np.testing.assert_allclose(out[k + "simple25"], ref[k + "now"][:n, 0], atol=1e-6)
        print(k, flush=True)
    np.savez(store("pressure"), **out)


if __name__ == "__main__":
    main()
