"""Preserve legal paths while matching first and second event probabilities."""

import numpy as np
from crocoiteeuclasefoamjoint16 import clock, design
from crocoiteeuclaseglintroll16 import ALLOW, ROLE, SPLITS, V, data, foam, load, store
from scipy.special import expit, logit


def branch(x, w, mask, r, j, timing):
    # Joint probability of each follow-up given the first identity, marginal over time.
    conditional = []
    for start in range(0, len(r), 2048):
        i = r[start : start + 2048]
        a = j[start : start + 2048]
        h = w[i]
        role = ROLE[a]
        logits = np.einsum("ijk,ik->ij", x[i], h[:, :-9])
        logits += np.einsum("ijk,ik->ij", role[:, :, :3], h[:, -9:-6])
        raw = np.exp(logits) * mask[i] * ALLOW[a]
        total = np.einsum("ij,ijk->ik", raw, role)
        offset = h[:, -6:-3] @ clock(np.arange(6)).T
        scale = np.exp(
            offset[:, :, None] + clock(np.arange(6))[None, :, :1] * np.c_[h[:, -3:], np.zeros(len(h))][:, None, :]
        )
        mass = timing[i, a] / (1 + np.einsum("ijk,ik->ij", scale, total))
        q = raw * np.einsum("ijk,ik->ij", role, np.einsum("ij,ijk->ik", mass, scale))
        conditional.append(q)
    return np.vstack(conditional)


def variants(a, cross, key, p, v):
    hit = a[key + "hit"]
    two = a[key + "direct"]
    yield "same", p, v
    yield "second", p, 0.5 * (v + two)
    yield "first", 0.5 * (p + hit), None
    for name, weight in (("light", 0.25), ("half", 0.5), ("heavy", 0.75), ("full", 1)):
        yield name, p + weight * (hit - p), v + weight * (two - v)
    yield "nested", 0.5 * (p + hit), 0.5 * (v + a[key + "nested"])
    for tag in ("link", "reverse", "wrong"):
        yield tag, 0.5 * (p + cross[key + tag + "_hit"]), 0.5 * (v + cross[key + tag + "_second"])


def offset(first, probs, target):
    active = probs > 0
    cap = (first * active).sum(1)
    feasible = np.minimum(cap, target)
    ix = np.where(active)
    a = logit(probs[ix].clip(1e-15, 1 - 1e-15))
    lo = np.full(len(first), -50.0)
    hi = -lo
    for _ in range(35):
        mid = (lo + hi) * 0.5
        val = expit(a + mid[ix[0]])
        mass = np.bincount(ix[0], weights=val * first[ix], minlength=len(first))
        low = mass < feasible
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    result = np.zeros_like(first)
    result[ix] = val
    np.testing.assert_allclose((first * result).sum(1), feasible, atol=1e-8)
    return result


def main():
    b, _, _, _ = load()
    f = data()
    x = design(f, "sensors")
    r, j = np.where(f["mask"])
    role = ROLE[j]
    out = {}
    with (
        np.load(foam("path")) as ref,
        np.load(foam("joint")) as weights,
        np.load(foam("time")) as time,
        np.load(store("count")) as a,
        np.load(store("cross")) as cross,
    ):
        for split in SPLITS:
            key = split + "_"
            w = weights[key + "sensors_after"][b[key + "te"].argmax(0)]
            q = branch(x, w, f["mask"], r, j, time[key + "response"])
            prob = np.zeros_like(f["mask"], float)
            prob[r, j] = q.sum(1)
            base = ref[key + "joint_first"]
            p = base.sum(1)
            v = (base * prob).sum(1)
            byrole = np.einsum("ij,ijk->ik", q, role)
            for name, want, target in variants(a, cross, key, p, v):
                first = base * (want / p.clip(1e-15))[:, None]
                post = prob if target is None or name == "same" else offset(first, prob, target)
                scale = first[r, j] * post[r, j] / prob[r, j].clip(1e-20)
                second = np.zeros_like(first)
                np.add.at(second, r, q * scale[:, None])
                law = np.zeros((len(first), 11))
                law[:, 0] = 1 - first.sum(1)
                law[:, 1:3] = (first * (1 - post)).reshape(-1, 2, 25).sum(2)
                for h in range(4):
                    np.add.at(law, (r, 3 + 4 * (V[j] // 5) + h), byrole[:, h] * scale)
                np.testing.assert_allclose(law.sum(1), 1, atol=1e-8)
                np.testing.assert_allclose(law[:, 3:].sum(1), second.sum(1), atol=1e-9)
                assert law.min() > -1e-9 and ((first + second) @ np.eye(10)[V]).max() < 1 + 1e-8
                if name == "same":
                    np.testing.assert_allclose(law, ref[key + "joint_law"], atol=1e-8)
                    np.testing.assert_allclose(second, ref[key + "joint_second"], atol=1e-8)
                for k, t in (("first", first), ("second", second), ("law", law)):
                    out[key + name + "_" + k] = t
            print(split)
    np.savez(store("align"), **out)


if __name__ == "__main__":
    main()
