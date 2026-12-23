"""Recreate both stages of the Trio sightline model for exact first calls."""

import numpy as np
from crocoitetriobase16 import inputs
from crocoitetriopeek16 import EDGE, OLD, K, R, V, make


def features(z, a, line):
    with np.load(OLD) as f:
        r, j = f["r"], f["j"]
    with np.load(EDGE) as f:
        s, pair, slot, live = [f[k] for k in ("s", "pair", "slot", "live")]
    legal = live[:, K] & live[:, V]
    allowed = live[r[:, None], R[j]]
    selected = pair[r] == j
    x = make(z, a, r, j)("view")
    _, design = inputs(z, a)
    base = design("full")
    friend = line[r[:, None], R[j], V[j, None], 0]

    def blocks(ray):
        now = ray[:, :, 0]
        near = ray[:, :, 1:3].any(2)
        far = ray[:, :, 3:5].any(2)
        change = ray[:, :, 5]
        return now, near, far, change

    def stage1(ray):
        cols = [base]
        for src, dst in ((K, V), (V, K)):
            now, near, far, change = blocks(ray[:, src, dst])
            cols.append(np.stack([now, near, far, ~now & near, change, ~now & change], 2))
        return np.concatenate(cols, axis=2)

    def stage2(ray):
        current, near, far, f = blocks(ray[r[:, None], R[j], K[j, None]])
        extra = np.stack([friend, current, near, far, f, friend & near, ~current & near, ~current & f], 2).astype("f")
        return np.concatenate([x, extra], 2)

    return (s, r, j, pair, slot, legal, allowed, selected), stage1, stage2
