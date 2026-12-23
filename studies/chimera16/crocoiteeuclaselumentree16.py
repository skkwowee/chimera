"""Rebuild Jolt's legal path measure and group by attacker and victim survival."""

import numpy as np
from crocoiteeuclaseinletroll16 import ALLOW, ROLE, R, T, V
from crocoiteeuclasejoltroll16 import allocate, blocks, inlet, offset
from crocoiteeuclasejoltside16 import data as pairs
from crocoiteeuclasejoltside16 import store as jolt
from crocoiteeuclasejoltwin16 import SIDE
from crocoiteeuclaselumencap16 import SPLITS, data, load, store


def paths(b, z, f, ref, net, prior, w, q, split):
    key = split + "_"
    k = key + "turn_"
    base = ref[k + "first"]
    r, j = prior["row"], prior["first"]
    continuation = np.zeros_like(base)
    continuation[r, j] = prior[k + "mass"] / base[r, j].clip(1e-20)
    first = net[key + "guard_roundHalf_first"]
    post = offset(first, continuation.clip(0, 1), ref[k + "second"].sum(1))
    remap = np.full(len(base), -1)
    remap[q] = np.arange(len(q))
    select = remap[r] >= 0
    r, j = r[select], j[select]
    field = dict(blocks(b, z, f))["turn"]
    p = allocate(f, r, j, field, w[key + "turn"][b[key + "te"].argmax(0)])
    direction = prior[key + "direction"][select]
    weights = p * (first * post)[r, j, None]
    path = np.zeros((len(q), 51, 51))
    path[:, 50, 50] = 1 - first[q].sum(1)
    path[:, :50, 50] = (first * (1 - post))[q]
    path[remap[r, None], j[:, None], T] = weights * direction
    path[remap[r, None], j[:, None], R] = weights * (1 - direction)
    assert not path[:, :50, :50][:, ~ALLOW].any()
    assert path.min() > -1e-10
    path = path.clip(0)
    for tag, val in (("first", path.sum(2)[:, :50]), ("second", path.sum(1)[:, :50])):
        np.testing.assert_allclose(val, net[key + "guard_roundHalf_" + tag][q], atol=1e-8)
    return path


def reduce(path, g, h):
    victims = np.r_[V, -1]
    role = np.zeros((51, 51), int)
    role[:50, 50] = 1 + V // 5
    role[:50, :50] = 3 + 4 * (V[:, None] // 5) + ROLE.argmax(2)

    def died(slot):
        one = slot[:, None] == victims
        return one[:, :, None] | one[:, None, :]

    ids = died(h) * 1 + died(g) * 2
    first = []
    second = []
    law = []
    for i in range(4):
        mass = path * (ids == i)
        first.append(mass.sum(2)[:, :50])
        second.append(mass.sum(1)[:, :50])
        law.append(np.stack([mass[:, role == j].sum(1) for j in range(11)], 1))
    return dict(first=np.stack(first, 1), second=np.stack(second, 1), law=np.stack(law, 1))


def main():
    b, d, v = data()
    _, z, _, _ = load()
    f = pairs()
    with np.load(store("cap")) as cap:
        q, i = cap["q"], cap["i"]
    g, h = v["g"][i], v["v"][i]
    out = dict(q=q, i=i, g=g, h=h)
    with (
        np.load(inlet("roll")) as ref,
        np.load(inlet("prior")) as prior,
        np.load(inlet("choice")) as w,
        np.load(jolt("roll")) as net,
    ):
        for split in SPLITS:
            path = paths(b, z, f, ref, net, prior, w, q, split)
            group = reduce(path, g, h)
            np.testing.assert_allclose(group["law"].sum(1), net[split + "_guard_roundHalf_law"][q], atol=1e-8)
            deaths = (group["first"] + group["second"]) @ np.eye(10)[V]
            np.testing.assert_allclose(
                group["law"] @ SIDE, deaths[:, :, 5:].sum(2) - deaths[:, :, :5].sum(2), atol=1e-8
            )
            for tag, val in group.items():
                out[split + "_" + tag] = val
            print(split, (group["law"].sum(2) < 1e-10).sum(0))
    np.savez(store("tree"), **out)


if __name__ == "__main__":
    main()
