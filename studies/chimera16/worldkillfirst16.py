"""Directional and reciprocal geometric exposure probes. Development only."""

from functools import partial

import numpy as np
from worldkillaccess16 import main, pose, prepare, trigger


def exposure(bank, context, possible, corner, speed, idx, u, i, j, peer, options, grid):
    base = bank["family"]
    edge = idx[u, i, j]
    rev = idx[u, j, i]
    lookup = np.full(len(options), -1)
    lookup[edge] = np.arange(len(edge))
    other = lookup[rev]
    assert (rev >= 0).all() and (other >= 0).all()
    np.testing.assert_array_equal(other[other], np.arange(len(u)))
    both = possible & possible[other]
    out = options[edge, 3:5, :, 0]
    back = options[rev, 3:5, :, 1]
    axial = options[edge, 5:7, :, 0]
    np.testing.assert_array_equal(out[:, :, [1, 3, 7]] & possible[:, None, None], grid[:, 3:])

    def pool(x):
        return x.any(1).mean(1) * possible

    side = pool(out)
    along = pool(axial)

    def first(x):
        return np.where(x.any(2), x.argmax(2), 8)

    a, b = first(out), first(back)

    def leads(x, y, gap=0):
        return (x + gap < y).any(1) & both

    before = leads(a, b)
    after = leads(b, a)
    tie = ((a == b) & (a < 8)).any(1) & both
    joint = pool(out & back) * both
    for name, mask in [
        ("side", side > 0),
        ("axial", along > 0),
        ("first", before),
        ("exposed", after),
        ("tie", tie),
        ("joint", joint > 0),
        ("first_wide", leads(a, b, 1)),
        ("exposed_wide", leads(b, a, 1)),
    ]:
        m = mask & (base[:, 7] > 0)
        print(name, "edges, trade edges, trade reads", mask.sum(), m.sum(), len(np.unique(u[m])), flush=True)

    def model(*x):
        return np.c_[base, possible, *x]

    common = model(side, both, joint)

    def order(x, y, gap=0):
        return np.c_[common, leads(x, y, gap), leads(y, x, gap)]

    wrong = idx[u, i, peer[u, j]]
    assert (wrong >= 0).all()
    bank.update(
        lane=model(corner),
        side=model(side),
        axial=model(along),
        combined=model(side, along),
        wrong=model(pool(options[wrong, 3:5, :, 0])),
        joint=common,
        order=order(a, b),
        wide=order(a, b, 1),
        anylead=np.c_[common, before | after],
        tie=np.c_[common, tie],
    )
    tests = (
        [("side", k) for k in ("family", "lane", "axial", "wrong")]
        + [("combined", "side"), ("combined", "axial"), ("joint", "side")]
        + [("order", k) for k in ("side", "joint", "wide", "anylead", "tie", "family")]
    )
    values = [("order", "direct"), ("side", "direct"), ("combined", "direct"), ("order", "side")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(
            trigger,
            pose=partial(pose, history=True, extension=partial(prepare, extension=exposure, detailed=True)),
            output="worldkillfirst16",
        ),
        edges=True,
    )
