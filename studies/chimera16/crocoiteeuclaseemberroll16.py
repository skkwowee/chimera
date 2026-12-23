"""Integrate every first and second pair with no observed next casualty as input."""

import numpy as np
from crocoiteeuclasearcbranch16 import V
from crocoiteeuclaseemberrace16 import ALLOW, MODES, ROLE, SPLITS, features, load, store


def roll(x, mask, w, v):
    first = np.exp(np.einsum("ijk,ik->ij", x, w)) * mask
    first /= 1 + first.sum(1, keepdims=True)
    second = np.zeros_like(first)
    law = np.zeros((len(first), 11))
    law[:, 0] = 1 - first.sum(1)
    base = np.einsum("ijk,ik->ij", x, v[:, :-3])
    row, col = np.where(mask)
    for start in range(0, len(row), 8192):
        q = slice(start, start + 8192)
        i, j = row[q], col[q]
        raw = np.exp(base[i] + np.einsum("ijk,ik->ij", ROLE[j, :, :3], v[i, -3:])) * mask[i] * ALLOW[j]
        none = first[i, j] / (1 + raw.sum(1))
        mass = raw * none[:, None]
        np.add.at(second, i, mass)
        side = V[j] // 5
        np.add.at(law, (i, 1 + side), none)
        byrole = np.einsum("ij,ijk->ik", mass, ROLE[j])
        for k in range(4):
            np.add.at(law, (i, 3 + 4 * side + k), byrole[:, k])
    np.testing.assert_allclose(law.sum(1), 1)
    np.testing.assert_allclose(law[:, 3:].sum(1), second.sum(1), atol=1e-10)
    survival = 1 - (first + second) @ np.eye(10)[V]
    assert survival.min() > -1e-8
    return first, second, law


def main():
    b, _, _, _ = load()
    with np.load(store("pair")) as f:
        f = dict(f)
    out = {}
    with np.load(store("race")) as weights:
        for split in SPLITS:
            m = b[split + "_te"]
            assert (m.sum(0) == 1).all()
            fold = m.argmax(0)
            for name in MODES:
                key = split + "_" + name
                p, q, law = roll(features(f, name), f["mask"], weights[key][fold], weights[key + "_after"][fold])
                out[key + "_first"] = p
                out[key + "_second"] = q
                out[key + "_law"] = law
            print(split)
    np.savez(store("roll"), **out)


if __name__ == "__main__":
    main()
