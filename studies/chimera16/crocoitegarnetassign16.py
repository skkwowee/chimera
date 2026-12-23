"""Preserve every side-count forecast. Redistribute exact singles
and doubles using directed duel branches. Evaluate as spectator only."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitegarnetfuse16 import BITS, groups, target
from crocoitepinchedges16 import edges


def fuse(law, path, feed, illegal):
    bucket = groups()
    mass = law @ bucket
    goal, tie = target(path, feed, illegal)
    goal += mass * tie[:, None]
    goal *= mass > 1e-14
    goal /= goal.sum(1, keepdims=True)
    revised = law * ((goal / mass.clip(1e-14)) @ bucket.T)
    np.testing.assert_allclose(revised @ bucket, goal, atol=1e-8)
    return revised


def assign(base, v, live, mode):
    law = base.copy()
    a, w = edges()
    n = len(base)
    branches = v[:, 52:].reshape(n, 50, 6)
    pos = np.arange(n)
    perm = rotate(live) if mode == "wrong" else np.broadcast_to(np.arange(10), live.shape)
    # Single casualties are exact identities in the one-gun-loss hypothesis.
    for start in (0, 5):
        slots = np.arange(start, start + 5)
        cols = 1 << slots
        single = (branches[:, :, 0] @ np.eye(10)[w])[pos[:, None], perm[:, slots]]
        denom = single.sum(1, keepdims=True)
        law[:, cols] = np.where(
            denom > 1e-12, single / denom.clip(1e-12) * base[:, cols].sum(1, keepdims=True), base[:, cols]
        )
    if mode == "single":
        return law
    # Known fast/slow trades kill the shooter. Otherwise weight legal
    # second slots by the conditional distribution given first victim.
    i, j = np.triu_indices(10, 1)
    cols = (1 << i) + (1 << j)
    matrix = np.zeros((n, 10, 10))
    matrix[:, i, j] = matrix[:, j, i] = base[:, cols]
    same = w[:, None] // 5 == np.arange(10) // 5
    other = np.arange(10) != a[:, None]
    total = np.zeros_like(matrix)
    for allowed, amount in (
        (same, branches[:, :, 4:].sum(2)),
        (~same & other, branches[:, :, 3]),
        (~other, branches[:, :, 1:3].sum(2)),
    ):
        weight = matrix[:, w, :] * allowed
        denom = weight.sum(2, keepdims=True)
        value = weight / denom.clip(1e-18) * amount[:, :, None]
        for k in range(10):
            total[:, k] += value[:, w == k].sum(1)
    total += total.transpose(0, 2, 1).copy()
    p = total[pos[:, None], perm[:, i], perm[:, j]]
    for count in range(3):
        pick = ((i < 5).astype(int) + (j < 5)) == count
        ix = cols[pick]
        norm = p[:, pick].sum(1, keepdims=True)
        law[:, ix] = np.where(
            norm > 1e-12, p[:, pick] / norm.clip(1e-12) * base[:, ix].sum(1, keepdims=True), base[:, ix]
        )
    np.testing.assert_allclose(law @ FREQ, base @ FREQ, atol=1e-8)
    assert (law @ BITS)[~live].max() < 1e-7
    return law


FREQ = np.eye(36)[(6 * BITS[:, :5].sum(1) + BITS[:, 5:].sum(1)).astype(int)]
