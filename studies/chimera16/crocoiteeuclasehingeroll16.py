"""Change the winner of a hypothetical duel while preserving matchup and continuation mass."""

import numpy as np
from crocoiteeuclaseglintalign16 import ROLE, branch, design, foam, offset
from crocoiteeuclaseglintrate16 import store as glint
from crocoiteeuclasehingeduel16 import SPLITS, R, T, V, data, load, store
from crocoiteeuclasehingescore16 import pack, unpack


def options(key, m, p):
    yield "glint", p
    yield "coin", np.full_like(p, 0.5)
    for bank, tags in (
        ("duel", ("base", "action", "full", "team")),
        ("kit", ("gunwrong", "gunaim", "turn", "cue")),
        ("time", ("time", "flat", "blind", "reverse")),
        ("pulse", ("order", "threshold")),
    ):
        with np.load(store(bank)) as a:
            for name in tags:
                yield name, a[key + name]
    with np.load(store("kit")) as a:
        turn = a[key + "turn"]
        yield "half", 0.5 * (p + turn)
        yield "fixed", offset(m, turn, (m * p).sum(1))
        target = a[key + "directflags"] * m.sum(1)
        yield "direct", offset(m, turn, target)
        yield "partial", offset(m, turn, 0.5 * (target + (m * turn).sum(1)))


def feasible(first, base, prob, target):
    # A last survivor killed first can remove all legal replies.
    mask = prob > 0
    before = (base * mask).sum(1)
    after = (first * mask).sum(1)
    assert (before + 1e-8 >= target).all()
    weight = np.where(after < target, (before - target) / (before - after).clip(1e-14), 1).clip(0, 1)
    return base + weight[:, None] * (first - base), weight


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
            for name, direction in options(key, m, p):
                first, weight = feasible(pack(m, direction), base, prob, target)
                np.testing.assert_allclose(first[:, T] + first[:, R], m, atol=1e-10)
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
                    print(name, ((weight < 1) & f["keep"]).sum())
                for k, t in (("first", first), ("second", second), ("law", law)):
                    out[key + name + "_" + k] = t
            print(split)
    np.savez(store("roll"), **out)


if __name__ == "__main__":
    main()
