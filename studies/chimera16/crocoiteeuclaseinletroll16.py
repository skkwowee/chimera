"""Reassign second opponents within each branch, retaining event and directional probabilities."""

import numpy as np
from crocoiteeuclasearcbranch16 import ROLE
from crocoiteeuclaseinletchoice16 import ALLOW, SPLITS, TAGS, G, R, T, V, blocks, data, design, load, store
from crocoiteeuclaseinletprior16 import hinge


def allocate(f, r, j, x, w):
    legal = f["mask"][r][:, T] & ALLOW[j][:, T]
    repeat = (G[j, None] == G[T]) | (G[j, None] == V[T])
    logits = np.einsum("ijk,ik->ij", x, w[:, :-1])[r] + repeat * w[r, -1, None]
    a = np.exp(logits) * legal
    return a / a.sum(1, keepdims=True).clip(1e-20)


def aggregate(r, j, first, mass, choice, direction):
    active = mass > 0
    np.testing.assert_allclose(choice[active].sum(1), 1)
    weight = choice * mass[:, None]
    q = np.zeros((len(r), 50))
    q[:, T] = weight * direction
    q[:, R] = weight - q[:, T]
    assert q.min() > -1e-10 and not q[~ALLOW[j]].any()
    ids, start = np.unique(r, return_index=True)
    second = np.zeros_like(first)
    second[ids] = np.add.reduceat(q, start, axis=0)
    roles = np.einsum("ij,ijk->ik", q, ROLE[j])
    law = np.zeros((len(first), 11))
    law[:, 0] = 1 - first.sum(1)
    law[:, 1:3] = first.reshape(-1, 2, 25).sum(2)
    side = V[j] // 5
    np.add.at(law, (r, side + 1), -mass)
    for k in range(4):
        np.add.at(law, (r, 3 + side * 4 + k), roles[:, k])
    assert law.min() > -1e-8 and ((first + second) @ np.eye(10)[V]).max() < 1 + 1e-8
    np.testing.assert_allclose(law.sum(1), 1, atol=1e-8)
    np.testing.assert_allclose(law[:, 3:].sum(1), second.sum(1), atol=1e-8)
    return second, law


def main():
    b, z, _, _ = load()
    f = data()
    fields = dict(blocks(b, z, f))
    out = {}
    with np.load(store("prior")) as prior, np.load(store("choice")) as fit, np.load(hinge("fuse")) as ref:
        r, j = prior["row"], prior["first"]
        for split in SPLITS:
            key = split + "_"
            fold = b[key + "te"].argmax(0)
            base = prior[key + "match"]
            direction = prior[key + "direction"]
            mass = prior[key + "turn_mass"]

            turn = allocate(f, r, j, fields["turn"], fit[key + "turn"][fold])
            for name in ("glint", "hinge", *TAGS, "half", "light", "back"):
                source = "glint" if name in ("back", "glint") else "turn"
                if name in ("glint", "hinge"):
                    choice = base
                elif name in ("half", "light", "back"):
                    alpha = {"half": 0.5, "light": 0.25, "back": 1}[name]
                    choice = base + alpha * (turn - base)
                else:
                    choice = allocate(f, r, j, design(fields, name), fit[key + name][fold])

                k = key + source + "_"
                second, law = aggregate(
                    r, j, ref[k + "first"], prior[k + "mass"] if source == "glint" else mass, choice, direction
                )
                if name in ("glint", "hinge"):
                    np.testing.assert_allclose(second, ref[k + "second"], atol=1e-8)
                    np.testing.assert_allclose(law, ref[k + "law"], atol=1e-8)
                for field, val in (("first", ref[k + "first"]), ("second", second), ("law", law)):
                    out[key + name + "_" + field] = val
            print(split)
    np.savez(store("roll"), **out)


if __name__ == "__main__":
    main()
