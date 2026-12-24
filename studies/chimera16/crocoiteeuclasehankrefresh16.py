"""Recompute side, pair and round probabilities while substituting one live player's view angles."""

import numpy as np
from crocoiteeuclasefilamentpair16 import features
from crocoiteeuclasehankdistill16 import data, expit, filament, folds, read, store, weave
from crocoiteeuclaselumenfield16 import rotate


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    w = read("weights", store)
    f = read("fit", filament)
    p = read("pair", filament)
    n = int(h["size"])
    i, u, v = p["i"], p["u"], p["v"]
    m = len(i)
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    group = 2 * i + (u >= 5)
    first = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    raw = next(x[:m, :-8] for name, x in features(h, z) if name == "now")
    live = h["x"][:n, -1, :, 0] > 0
    alt = rotate(live)
    current = z["now"][:m]

    def change(j, tag):
        other = z[tag][:m]
        a = np.where(u == j, other[:, 0], current[:, 0])
        b = np.where(v == j, other[:, 1], current[:, 1])
        c, d = current[:, 4], current[:, 5]
        return np.c_[a, b, a * c, b * d, c, d, a * b, a * b * c * d]

    out = dict(live=live, alt=alt)
    for k, _, test in folds(b, h["src"]):
        te = test[:n]
        coef = w[k + "pair"][te[i], 1:]
        offset = (coef[:, :-8] * raw).sum(1)
        for tag in ["fixed", "wrong", "moved"]:
            result = []
            for j in range(10):
                q = change(j, tag)

                def peak(side, q=q):
                    return np.maximum.reduceat(q[:, [0, 2, 4, 6]] * side[:, None], start, axis=0)

                x = np.c_[h["rich"][:n], peak(u < 5), peak(u >= 5)]

                def predict(name, k=k, te=te, x=x):
                    c = w[k + name][te]
                    return expit(c[:, 0] + (c[:, 1:] * x).sum(1))

                inc = predict("inc")
                side = predict("side")
                mass = np.c_[1 - inc, inc * side, inc * (1 - side)]
                direct = predict("direct")
                val = (mass * f[k + "nowprice"]).sum(1)
                score = offset + (coef[:, -8:] * q).sum(1)
                prob = np.exp(score - np.maximum.reduceat(score, first)[group])
                prob /= np.add.reduceat(prob, first)[group]
                pair = prob * mass[i, 1 + (u >= 5).astype(int)]
                if j == 0:
                    off = ~live[:, j]
                    np.testing.assert_allclose(prob[off[i]], p[k + "now"][off[i]], atol=1e-6)
                    np.testing.assert_allclose(direct[off], f[k + "nowdirect"][off], atol=1e-6)

                def total(mask, pair=pair):
                    return np.bincount(i, weights=pair * mask, minlength=n)

                result.append(np.c_[total(u == j), total(v == j), direct, val, mass])
            out[k + tag] = np.stack(result, 1)
            print(k, tag, flush=True)
    np.savez(store("refresh"), **out)


if __name__ == "__main__":
    main()
