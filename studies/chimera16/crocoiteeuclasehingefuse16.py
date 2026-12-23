"""Combine fresh matchup selection and conversion, reroll legal replies with fixed global volume."""

import numpy as np
from crocoiteeuclasehingeroll16 import (
    ROLE,
    SPLITS,
    V,
    branch,
    data,
    design,
    feasible,
    foam,
    glint,
    load,
    offset,
    pack,
    store,
    unpack,
)


def options(key, m, p):
    yield "glint", pack(m, p)
    with np.load(store("match")) as a, np.load(store("kit")) as k:
        turn = k[key + "turn"]
        for name in ("base", "wrong", "old", "aim", "turn"):
            q = a[key + name] * m.sum(1, keepdims=True)
            yield name, pack(q, p)
        yield "both", pack(q, turn)
        yield "soft", pack(0.5 * (m + q), 0.5 * (p + turn))
        yield "mix", pack(0.5 * (m + q), p)
        yield "turnOnly", pack(m, turn)


def main():
    b, _, _, _ = load()
    f = data()
    x = design(f, "sensors")
    r, j = np.where(f["mask"])
    role = ROLE[j]
    out = {}
    with np.load(glint("align")) as ref, np.load(foam("joint")) as weights, np.load(foam("time")) as time:
        for split in SPLITS:
            key = split + "_"
            w = weights[key + "sensors_after"][b[key + "te"].argmax(0)]
            q = branch(x, w, f["mask"], r, j, time[key + "response"])
            prob = np.zeros_like(f["mask"], float)
            prob[r, j] = q.sum(1)
            base = ref[key + "half_first"]
            target = ref[key + "half_second"].sum(1)
            m, p = unpack(base)
            byrole = np.einsum("ij,ijk->ik", q, role)
            for name, candidate in options(key, m, p):
                first, weight = feasible(candidate, base, prob, target)
                np.testing.assert_allclose(first.sum(1), base.sum(1), atol=1e-10)
                post = offset(first, prob, target)
                scale = first[r, j] * post[r, j] / prob[r, j].clip(1e-20)
                second = np.zeros_like(first)
                np.add.at(second, r, q * scale[:, None])
                law = np.zeros((len(first), 11))
                law[:, 0] = 1 - first.sum(1)
                law[:, 1:3] = (first * (1 - post)).reshape(-1, 2, 25).sum(2)
                for h in range(4):
                    np.add.at(law, (r, 3 + 4 * (V[j] // 5) + h), byrole[:, h] * scale)
                np.testing.assert_allclose(law.sum(1), 1, atol=1e-8)
                np.testing.assert_allclose(target, second.sum(1), atol=1e-8)
                assert law.min() > -1e-9 and ((first + second) @ np.eye(10)[V]).max() < 1 + 1e-8
                if name == "glint":
                    np.testing.assert_allclose(law, ref[key + "half_law"], atol=1e-8)
                    np.testing.assert_allclose(second, ref[key + "half_second"], atol=1e-8)
                if split == "strict":
                    print(name, ((weight < 0.99999) & f["keep"]).sum())
                for k, t in (("first", first), ("second", second), ("law", law)):
                    out[key + name + "_" + k] = t
            print(split)
    np.savez(store("fuse"), **out)


if __name__ == "__main__":
    main()
