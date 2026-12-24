"""Fit pooled next-victim heads at constant effective mass with explicit context indicators."""

import numpy as np
from crocoiteeuclasewarpsample16 import expit, fit, folds
from crocoiteeuclaseweftdata16 import data, read, store


def options(z):
    for tag in ["base", "view", "wrong", "stale"]:
        yield tag, np.c_[z[tag], z["role"]]
    for tag in ["sound", "fake"]:
        yield tag, np.c_[z["view"], z["role"], z[tag]]
    yield "none", z["view"]
    yield "flag", np.c_[z["view"], z["role"][:, 0]]
    yield "side", np.c_[z["view"], z["role"][:, :2]]
    yield "swap", np.c_[z["view"], z["swap"]]
    yield "interact", np.c_[z["view"], z["role"], z["view"][:, 8:17] * z["role"][:, :1]]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("data", store)
    kill = z["role"][:, 0] > 0
    out = {}
    for k, tr, te in folds(b, z["src"]):
        assert not tr[te, np.arange(len(te))].any()
        for name, x in options(z):
            for weight in [0, 0.25, 0.5, 0.75, 1] if name in ["view", "sound"] else [0.5]:
                mask = tr * kill
                other = tr * ~kill
                w = weight * mask / mask.sum(1, keepdims=True) + (1 - weight) * other / other.sum(1, keepdims=True)
                keep = (w > 0).any(0)
                coef = fit(x[keep], z["y"][keep], 4000 * w[:, keep], 65)[te[kill]]
                out[k + name + str(int(weight * 100))] = expit(coef[:, 0] + (x[kill] * coef[:, 1:]).sum(1))
            print(k, name)
    np.savez(store("mix"), **out)


if __name__ == "__main__":
    main()
