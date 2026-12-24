"""Fit branch prices with casualty resources and deviations from eligible responder means."""

import numpy as np
from crocoiteeuclaseshuttlelaw16 import data, folds, heddle, read, store, weave
from crocoiteeuclaseweaveprice16 import expit, fit, target, values


def resources(h, g):
    live = g["live"]
    kit = h["kit"].astype(bool)
    assert not (kit & ~live).any() and not kit[:, :5].any()
    speed = np.exp(-g["path"] / 650)
    slack = g["slack"].clip(-5, 8) / 8
    count = live.reshape(-1, 2, 5).sum(2)
    # How much of the initial margin does this CT uniquely supply?
    best = slack.max(1)
    nextbest = np.sort(slack, axis=1)[:, -2]
    gap = (slack == best[:, None]) * (best - nextbest)[:, None] * (count[:, 1, None] > 1)
    only = kit & (kit.sum(1, keepdims=True) == 1)
    result = np.stack([h["x"][:, -1, :, 0] / 100, h["gear"], speed, kit, slack, gap, only], 2) * live[:, :, None]
    return result


def loss(x, i, v):
    return x[i, v] * np.where(v < 5, -1.0, 1.0)[:, None]


def net(x, i, u, v, ret):
    return loss(x, i, v) + loss(x, i, u) * ret[:, None]


def helper(g, x, i, v, j):
    # Compare only teammates eligible for this particular return.
    side = np.arange(10) // 5 == v[:, None] // 5
    legal = g["live"][i] & side & (np.arange(10) != v[:, None])
    avg = (x[i] * legal[:, :, None]).sum(1) / legal.sum(1).clip(1)[:, None]
    return (x[i, j] - avg) * np.where(v < 5, 1.0, -1.0)[:, None]


def options():
    return dict(
        weave=([], []),
        health=([0, 1], []),
        route=([0, 1, 2], []),
        loss=([0, 1, 2, 3, 4, 5, 6], []),
        travel=([0, 1, 2, 3, 4, 5, 6], [2]),
        kit=([0, 1, 2, 3, 4, 5, 6], [2, 3, 4]),
        full=([0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6]),
    )


def main():
    b, *_ = data()
    h = read("data", weave)
    g = read("grid", heddle)
    x = resources(h, g)
    r = h["r"]
    i = np.arange(len(r))
    u, v, j = h["actor"], h["victim"], h["responder"]
    delta = net(x, i, u, v, j >= 0) * h["yes"][:, None]
    extra = helper(g, x, i, v, j) * (j >= 0)[:, None]
    branch = values(g)["full"]
    truth = target(h, g, "rolling")
    base = np.c_[h["rich"], branch[i, truth]]
    out = {}
    ref = read("price", weave)
    for tag, (a, c) in options().items():
        design = np.c_[base, delta[:, a], extra[:, c]]
        for k, tr, te in folds(b, h["src"]):
            weights = tr / np.bincount(r)[r]
            weights *= 500 / weights.sum(1, keepdims=True)
            coef = fit(design, h["win"], weights, 3)
            out[k + tag] = coef
            if tag == "weave":
                n = int(h["size"])
                w = coef[te[:n]]
                off = 1 + h["rich"].shape[1]
                baseline = w[:, 0] + (w[:, 1:off] * h["rich"][:n]).sum(1)
                prob = expit(baseline[:, None] + np.einsum("ijk,ik->ij", branch[:n], w[:, off:]))
                np.testing.assert_allclose(prob, ref[k + "fullrolling"], atol=1e-7)
        print(tag, flush=True)
    np.savez(store("value"), **out)


if __name__ == "__main__":
    main()
