"""Adjust integrated shooter side without replacing matchup or total encounter forecasts."""

import numpy as np
from crocoiteeuclasehingeroll16 import feasible, offset, pack, unpack
from crocoiteeuclaseinletroll16 import aggregate, allocate, blocks
from crocoiteeuclasejoltscore16 import forecasts
from crocoiteeuclasejoltside16 import SPLITS, data, inlet, load, store

TAGS = (
    "inlet",
    "responseSide",
    "link_round",
    "context",
    "contextSide",
    "contextSideHalf",
    "stock_pool",
    "link_pool",
    "guard_pool",
    "guard_poolHalf",
    "guard_round",
    "guard_roundHalf",
    "guard_kill",
    "guard_single",
    "wrong_pool",
)


def simulate(f, b, z, ref, prior, w, split, options):
    key = split + "_"
    k = key + "turn_"
    base = ref[k + "first"]
    target = ref[k + "second"].sum(1)
    r, j = prior["row"], prior["first"]
    continuation = np.zeros_like(base)
    continuation[r, j] = prior[k + "mass"] / base[r, j].clip(1e-20)
    continuation = continuation.clip(0, 1)
    field = dict(blocks(b, z, f))["turn"]
    pooled = allocate(f, r, j, field, w[key + "turn"][b[key + "te"].argmax(0)])
    direction = prior[key + "direction"]
    m, p = unpack(base)
    out = {}
    for name, side in options:
        first1 = pack(m, offset(m, p, side * m.sum(1)))
        first, weight = feasible(first1, base, continuation, target)
        np.testing.assert_allclose(unpack(first)[0], m, atol=1e-9)
        post = offset(first, continuation, target)
        mass = first[r, j] * post[r, j]
        second, law = aggregate(r, j, first, mass, pooled, direction)
        np.testing.assert_allclose(second.sum(1), target, atol=1e-8)
        if name == "inlet":
            np.testing.assert_allclose(first, base, atol=1e-8)
            np.testing.assert_allclose(second, ref[k + "second"], atol=1e-8)
            np.testing.assert_allclose(law, ref[k + "law"], atol=1e-8)
        if split == "strict":
            print(name, ((weight < 0.99999) & f["keep"]).sum(), (np.abs(first - first1).sum(1) > 1e-6).sum())
        for tag, value in (("first", first), ("second", second), ("law", law)):
            out[key + name + "_" + tag] = value
    return out


def main():
    b, z, _, _ = load()
    f = data()
    out = {}
    with (
        np.load(inlet("roll")) as ref,
        np.load(inlet("prior")) as prior,
        np.load(inlet("choice")) as w,
        np.load(store("side")) as a,
        np.load(store("team")) as c,
    ):
        for split in SPLITS:
            options = dict(forecasts(split, ref[split + "_turn_first"], a, c))
            out.update(simulate(f, b, z, ref, prior, w, split, [(name, options[name]) for name in TAGS]))
    np.savez(store("roll"), **out)


if __name__ == "__main__":
    main()
