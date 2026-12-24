"""Fit pooled next-victim heads at constant effective mass with explicit context indicators."""

import numpy as np
from crocoiteeuclasewarpsample16 import expit, fit, folds
from crocoiteeuclaseweftdata16 import data, read, store


def options(z):
    add = read("path", store)
    np.testing.assert_array_equal(z["src"], add["src"])
    base = np.c_[z["view"], z["role"]]
    for tag in ["sound", "fake"]:
        yield tag, np.c_[base, z[tag]]
    yield "fire", np.c_[base, z["sound"][:, ::2]]
    yield "step", np.c_[base, z["sound"][:, 1::2]]
    for tag in ["motion", "rotated", "response", "fakecue", "recent", "swapped"]:
        yield tag, np.c_[base, z["sound"], add[tag]]
    yield "joint", np.c_[base, z["sound"], add["motion"], add["response"], add["recent"]]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("data", store)
    kill = z["role"][:, 0] > 0
    out = {}
    for k, tr, te in folds(b, z["src"]):
        assert not tr[te, np.arange(len(te))].any()
        for name, x in options(z):
            for weight in [0.25]:
                mask = tr * kill
                other = tr * ~kill
                w = weight * mask / mask.sum(1, keepdims=True) + (1 - weight) * other / other.sum(1, keepdims=True)
                keep = (w > 0).any(0)
                coef = fit(x[keep], z["y"][keep], 4000 * w[:, keep], 65)[te[kill]]
                out[k + name + str(int(weight * 100))] = expit(coef[:, 0] + (x[kill] * coef[:, 1:]).sum(1))
            print(k, name)
    np.savez(store("react"), **out)


if __name__ == "__main__":
    main()
