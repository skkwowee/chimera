"""Explicit probability of neither, T only, CT only, or both dealing damage after a death."""

import numpy as np
from crocoiteeuclasebobbinpredict16 import predict
from crocoiteeuclasebobbinvalue16 import data, design, expit, fit, folds, read, store


def sides(t, key, horizon):
    i, j = t["i"], t["j"]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    hit = t[key] <= horizon
    return np.stack([np.maximum.reduceat(hit & (j // 5 == side), start) for side in range(2)], 1)


def outputs(o, t, f):
    i, j = t["i"], t["j"]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    space = dict(design(o, t, f))["space"]

    def peak(x, side):
        return np.maximum.reduceat(x * (j[:, None] // 5 == side), start, axis=0)

    yield "space", space
    for tag in ["now", "old", "swap", "cue", "other"]:
        aim = f[tag if tag in ["old", "swap"] else "now"][:, 1:3]
        if tag in ["cue", "other"]:
            aim = np.c_[aim, f[tag][:, [2, 3, 4, 5]]]
        yield tag, np.c_[space, peak(aim, 0), peak(aim, 1)]


def main():
    b, *_ = data()
    o = read("data", store)
    t = read("task", store)
    f = read("field", store)
    r = o["r"]
    y = o["win"]
    out = {}
    for horizon in [32, 64, 128]:
        code = sides(t, "sent", horizon) @ np.array([1, 2])
        print(horizon, np.bincount(code), flush=True)
        out["code" + str(horizon)] = code
        options = dict(outputs(o, t, f))
        for k, tr, te in folds(b, o["src"]):
            key = k + str(horizon)
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            z = options["space"]
            for tag, x in options.items():
                if horizon != 64 and tag not in ["space", "now"]:
                    continue
                if horizon == 64:
                    out[k + tag + "direct"] = predict(x, y, r, tr, te, r >= 0, 3)
                p = predict(x, code > 0, r, tr, te, r >= 0)
                joint = predict(x, code == 3, r, tr, te, code > 0)
                single = predict(x, code == 1, r, tr, te, (code == 1) | (code == 2))
                mass = np.c_[1 - p, p * (1 - joint) * single, p * (1 - joint) * (1 - single), p * joint]
                np.testing.assert_allclose(mass.sum(1), 1)
                out[key + tag] = mass
            block = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
            a = fit(np.c_[z, block[code]], y, w, 3)[te]
            base = a[:, 0] + (a[:, 1:-3] * z).sum(1)
            out[key + "price"] = expit(base[:, None] + a[:, -3:] @ block.T)
    np.savez(store("impact"), **out)


if __name__ == "__main__":
    main()
