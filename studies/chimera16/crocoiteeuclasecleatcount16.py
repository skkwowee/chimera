"""Round-equal training for each conditional risk set. Hold regularization mass fixed."""

import numpy as np
from crocoiteeuclasewanelaw16 import OUT, data, designs, fit, folds, losses, predict, read, relay
from crocoiteeuclasewanelaw16 import store as wane


def store(k):
    return OUT / ("crocoiteeuclasecleat" + k + "-local.npz")


def balance(tr, r, eligible=None):
    mask = np.ones(len(r), bool) if eligible is None else eligible
    base = tr * mask
    size = np.bincount(r[mask], minlength=r.max() + 1)[r].clip(1)
    w = base / size
    return w * (base.sum(1) / w.sum(1))[:, None]


from crocoiteeuclasewaneprice16 import blocks
from scipy.special import expit


def law(x, count, obs, tr, te, r):
    # P(T>=1), P(T>=2|T>=1), P(CT>=1|T), P(CT>=2|CT>=1,T).
    t, c = obs.T
    p = predict(x, t > 0, balance(tr, r), te, 200)

    def repeat(x, target, side):
        return fit(x, target >= 2, balance(tr, r, (target > 0) & (count[:, side] > 1)), 120)[te]

    w = repeat(x, t, 0)
    q = expit(w[:, 0] + (x * w[:, 1:]).sum(1)) * (count[:, 0] > 1)
    first = np.c_[1 - p, p * (1 - q), p * q]
    z = np.c_[x, t > 0, t > 1]

    def branch(w):
        offset = w[:, 0] + (x * w[:, 1:-2]).sum(1)
        return expit(offset[:, None] + w[:, -2:] @ np.array([[0.0, 1, 1], [0.0, 0, 1]]))

    u = branch(fit(z, c > 0, balance(tr, r), 200)[te])
    v = branch(repeat(z, c, 1)) * (count[:, 1, None] > 1)
    prob = (first[:, :, None] * np.stack([1 - u, u * (1 - v), u * v], 2)).reshape(-1, 9)
    np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
    return prob


def main():
    b, d, src, n, f, a, count, route = data()
    obs = losses(f, 128)
    inputs = dict(designs(read("pair", relay), n, f))
    block = blocks(count, read("reach", wane)["toward2"], "slack")
    x = np.c_[route, block[np.arange(len(src)), obs @ np.array([3, 1])]]
    out = {}
    for k, tr, te in folds(b, src):
        for tag in ["access", "cue"]:
            out[k + tag] = law(inputs[tag], count, obs, tr, te, n["r"])
        w = fit(x, b["win"][src], balance(tr, n["r"]), 100)[te]
        prefix = 1 + route.shape[1]
        off = w[:, 0] + (w[:, 1:prefix] * route).sum(1)
        out[k + "price"] = expit(off[:, None] + np.einsum("ijk,ik->ij", block, w[:, prefix:]))
        print(k)
    np.savez(store("count"), **out)


if __name__ == "__main__":
    main()
