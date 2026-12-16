"""Compare learned separation weights with simple spacing and matched teammate assignments."""

import itertools

import numpy as np
from gapvalue15 import combine, main

# Of the 44 assignments with no fixed point, choose the least disruptive.
PERMS = np.array([p for p in itertools.permutations(range(5)) if all(i != j for i, j in enumerate(p))])


def match(z):
    assert len(PERMS) == 44
    cost = np.linalg.norm(z[:, :, :, None] - z[:, :, None], axis=-1)
    ix = np.arange(5)
    loss = sum(cost[:, :, i, PERMS[:, i]] for i in ix)
    order = PERMS[loss.argmin(2)]
    assert (order != ix).all()
    return order


def fields(base, z, p):
    def reassign(x):
        v = np.take_along_axis(p, match(x), axis=2)
        np.testing.assert_allclose(np.sort(v, axis=2), np.sort(p, axis=2), equal_nan=True)
        return combine(base, z, v)

    # Units are fixed ahead of folds. No test statistics enter rescaling.
    resources = z[:, :, :, :4] / np.array([100, 100, 5000, 5000])
    space = z[:, :, :, 4:8]
    gap = space[:, :, :, 0]
    soft = np.exp(3 * (gap - gap.max(2, keepdims=True)))
    soft = soft / soft.sum(2, keepdims=True)
    ranked = np.empty_like(p)
    np.put_along_axis(ranked, np.argsort(gap, axis=2, kind="stable"), np.sort(p, axis=2), axis=2)
    return dict(
        base=base,
        soft=combine(base, z, soft),
        ranked=combine(base, z, ranked),
        resource_match=reassign(resources),
        space_match=reassign(space),
        joint_match=reassign(np.concatenate([resources, space], 3)),
        forecast=combine(base, z, p),
    )


if __name__ == "__main__":
    main(fields, "gapmatch")
