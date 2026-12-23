"""Reconstruct exact death pairs by sequence class for nonlinear value integration."""

import numpy as np
from crocoiteeuclasearcbranch16 import ALLOW, ROLE, TIME, V, inputs
from crocoiteeuclasearcroll16 import (
    SPLITS,
    conditional,
    curves,
    load,
    path,
    prior,
    sequence,
    timeline,
    zen,
)
from crocoiteeuclasearcroll16 import store as arc
from crocoiteeuclasebownet16 import store
from crocoiteeuclaseopalinerace16 import order, truth
from crocoiteeuclasezephyrjoin16 import intervals

C, I, J = np.where(np.ones((11, 11, 11), bool))
ok = (
    ((C == 0) & (I == 10) & (J == 10))
    | ((C >= 1) & (C <= 2) & (I // 5 == C - 1) & (J == 10))
    | ((C >= 3) & (I // 5 == (C - 3) // 4) & (((C - 3) // 4 + ((C - 3) % 2 == 0)) % 2 == J // 5) & (I != J))
)
C, I, J = C[ok], I[ok], J[ok]
LOOK = np.full((11, 11, 11), -1)
LOOK[C, I, J] = np.arange(len(C))


def exact(b, f, split, x, weights, stages):
    n = len(x)
    joint = np.zeros((n, len(C)))
    row, col = np.where(f["mask"])
    mass = intervals(stages)[row, col]
    after = conditional(b, f, row, col, split, x, weights)
    law = sequence(row, col, stages, after)
    joint[:, 0] = law[:, 0]
    second = np.zeros((n, 50))
    for w, te in zip(weights, b[split + "_te"], strict=True):
        idx = np.where(te[row])[0]
        i, j = row[idx], col[idx]
        logits = x[i] @ w[:-5] + ROLE[j, :, :3] @ w[-5:-2]
        raw = np.exp(logits) * ALLOW[j] * f["mask"][i]
        factor = np.exp(TIME @ w[-2:])
        scale = mass[idx] / (1 + raw.sum(1, keepdims=True) * factor)
        single = scale.sum(1)
        pair = raw * (scale @ factor)[:, None]
        np.testing.assert_allclose(single + pair.sum(1), mass[idx].sum(1), atol=1e-10)
        np.add.at(joint, (i, LOOK[1 + V[j] // 5, V[j], 10]), single)
        u, v = np.where(pair > 0)
        h = j[u]
        label = 3 + 4 * (V[h] // 5) + ROLE[h, v].argmax(1)
        branch = LOOK[label, V[h], V[v]]
        assert (branch >= 0).all()
        np.add.at(joint, (i[u], branch), pair[u, v])
        np.add.at(second, (i[u], v), pair[u, v])
    np.testing.assert_allclose(joint @ np.eye(11)[C], law, atol=1e-10)
    np.testing.assert_allclose(second.sum(1), law[:, 3:].sum(1), atol=1e-10)
    assert not second[~f["mask"]].any()
    return joint, second


def observed(b):
    v, g, t, two, tie = order(b)
    label, _, _ = truth(b)
    index = LOOK[label, np.where(label > 0, v[:, 0], 10), np.where(two, v[:, 1], 10)]
    assert (index >= 0).all()
    return index


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        pair = dict(f)
    with np.load(arc("data")) as f:
        data = dict(f)
    out = {}
    with (
        np.load(prior("net")) as net,
        np.load(zen("precision")) as bank,
        np.load(arc("gap")) as gap,
        np.load(arc("branch")) as params,
    ):
        for split in SPLITS:
            combined = {**dict(bank), split + "_forward_64": gap[split + "_context_64"]}
            stages = dict(curves(timeline(net, split, a), combined, split))["forward"]
            for key in ("cue", "roster", "motion", "stale", "shuffle"):
                joint, second = exact(b, pair, split, inputs(pair, data, key), params[split + "_" + key], stages)
                out[split + "_" + key] = joint
                out[split + "_" + key + "_second"] = second
            print(split)
    np.savez(store("law"), **out)


if __name__ == "__main__":
    main()
