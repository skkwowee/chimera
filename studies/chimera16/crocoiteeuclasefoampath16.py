"""Compose a direct early duel and conditional late duel with a partially pooled reply."""

import numpy as np
from crocoiteeuclasearcbranch16 import G, V
from crocoiteeuclasefoamjoint16 import ALLOW, ROLE, SPLITS, clock, data, design, load, store
from crocoiteeuclasefoamtime16 import ember


def race(x, mask, w):
    p = np.exp(np.einsum("ijk,ik->ij", x, w)) * mask
    return p / (1 + p.sum(1, keepdims=True))


def paths(times, first, early, late, base):
    a = first[:, :, None] * times["response"]
    b = late * (1 - early.sum(1, keepdims=True))
    tail = times["response"][:, :, 1:]
    joint = np.concatenate([early[:, :, None], b[:, :, None] * tail / tail.sum(2, keepdims=True).clip(1e-20)], 2)
    yield "joint", a
    yield "hazard", joint
    yield "half", (a + joint) * 0.5
    yield "flat", first[:, :, None] * times["flat"]
    yield "frozen", base[:, :, None] * times["response"]


def integrate(x, w, mask, paths):
    n = len(x)
    out = {}
    for name, p in paths.items():
        first = p.sum(2)
        law = np.zeros((n, 11))
        law[:, 0] = 1 - first.sum(1)
        assert law[:, 0].min() > -1e-8
        out[name] = dict(
            first=first, early=p[:, :, 0], bins=p.sum(1), second=np.zeros_like(first), law=law, reply=np.zeros((n, 10))
        )
    q, p = np.where(mask)
    for start in range(0, len(q), 4096):
        r, j = q[start : start + 4096], p[start : start + 4096]
        h = w[r]
        side = V[j] // 5
        role = ROLE[j]
        logits = np.einsum("ijk,ik->ij", x[r], h[:, :-9])
        logits += np.einsum("ijk,ik->ij", role[:, :, :3], h[:, -9:-6])
        intensity = np.exp(logits) * mask[r] * ALLOW[j]
        totals = np.einsum("ij,ijk->ik", intensity, role)
        offset = h[:, -6:-3] @ clock(np.arange(6)).T
        scale = np.exp(
            offset[:, :, None] + clock(np.arange(6))[None, :, :1] * np.c_[h[:, -3:], np.zeros(len(h))][:, None, :]
        )
        denom = 1 + np.einsum("ijk,ik->ij", scale, totals)
        for name, probs in paths.items():
            dst = out[name]
            a = probs[r, j] / denom
            factors = np.einsum("ij,ijk->ik", a, scale)
            follow = intensity * np.einsum("ijk,ik->ij", role, factors)
            law = dst["law"]
            np.add.at(law, (r, 1 + side), a.sum(1))
            for k in range(4):
                np.add.at(law, (r, 3 + 4 * side + k), totals[:, k] * factors[:, k])
            np.add.at(dst["second"], r, follow)
            np.add.at(dst["reply"], r, (follow * role[:, :, 0]) @ np.eye(10)[G])
    for dst in out.values():
        law = dst["law"]
        np.testing.assert_allclose(law.sum(1), 1)
        np.testing.assert_allclose(law[:, 3:].sum(1), dst["second"].sum(1), atol=1e-9)
        np.testing.assert_allclose(law[:, [3, 7]].sum(1), dst["reply"].sum(1), atol=1e-9)
        assert ((dst["first"] + dst["second"]) @ np.eye(10)[V]).max() < 1 + 1e-8
    return out


def main():
    b, _, _, _ = load()
    f = data()
    out = {}
    rich = design(f, "sensors")
    common = design(f, "shared")
    with np.load(store("joint")) as fit, np.load(store("time")) as time, np.load(ember("roll")) as ref:
        for split in SPLITS:
            s = split + "_"
            fold = b[s + "te"].argmax(0)

            def predict(tag, x=rich, s=s, fold=fold):
                return race(x, f["mask"], fit[s + tag][fold])

            times = {tag: time[s + tag] for tag in ("response", "flat")}
            base = ref[s + "response_first"]
            forecasts = dict(paths(times, predict("sensors"), predict("early"), predict("late"), base))
            for tag, x, opts in [
                ("sensors", rich, forecasts),
                (
                    "shared",
                    common,
                    {"shared": predict("shared", common)[:, :, None] * times["response"], "fixed": forecasts["frozen"]},
                ),
            ]:
                for name, fields in integrate(x, fit[s + tag + "_after"][fold], f["mask"], opts).items():
                    for key, val in fields.items():
                        out[s + name + "_" + key] = val
            print(split)
    np.savez(store("path"), **out)


if __name__ == "__main__":
    main()
