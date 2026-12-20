"""Historical role controls for plantcall16.features. No outcome labels.

Slots are current carrier, closest living noncarrier T and closest living
CT by route to the carrier's nearer region. Missing roles are masked.
Movement gives presence, one-second XY path length and signed route gain
in each historical second, scaled by 250 units. Team counts are numbers of
players firing or losing HP, including those who subsequently died. Wrong
uses a cyclic permutation of living teammates. Single survivors stay fixed.
"""

import numpy as np
from history16 import OUT
from social16 import peer_index


def roles(d, h, ix, order):
    ix = np.asarray(ix)
    n = len(ix)
    a = np.arange(n)
    assert len(h) == len(d) and order.shape == (n, 2)
    live = h[ix, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    c = inv.argmax(1)
    assert (inv.sum(1) == 1).all() and live[a, c].all()
    paths = np.load(OUT / "forkpath-local.npz")["dist"][ix, order[:, 0], :, :, 0]
    other = live.copy()
    other[a, c] = False
    distance = np.where(other, paths[:, -1], np.inf)
    slots = np.column_stack([c, distance[:, :5].argmin(1), 5 + distance[:, 5:].argmin(1)])
    valid = np.column_stack([np.ones(n, bool), other[:, :5].any(1), live[:, 5:].any(1)])
    peers = peer_index(live)[a[:, None], slots]
    assert (live[a[:, None], slots] | ~valid).all()
    assert (live[a[:, None], peers] | ~valid).all()
    shots = np.load(OUT / "fireclock-local.npz")["counts"][ix]
    step = np.linalg.norm(np.diff(h[ix, -5:, :, :2], axis=1), axis=3)
    movement = [valid.astype(float)]
    counts = []
    actions = []

    def gather(values, who):
        return values[a[:, None], who] * valid

    for offset in (0, 1):
        end = 4 - 2 * offset
        start = end - 2
        xy = step[:, start:end].sum(1)
        advance = paths[:, 1 - offset] - paths[:, 2 - offset]
        movement.extend([gather(xy, slots) / 250, gather(advance, slots) / 250])
        fire = shots[:, start:end].any(1)
        hurt = h[ix, start - 5, :, 5] > h[ix, end - 5, :, 5]
        actions.append((fire, hurt))
        counts.extend([v.reshape(n, 2, 5).sum(2) for v in (fire, hurt)])
    move = np.column_stack(movement)
    team = np.column_stack([move, *counts])

    def add(who, offset):
        return np.column_stack([team, *[gather(v, who) for v in actions[offset]]])

    out = dict(move=move, team=team, actual=add(slots, 0), wrong=add(peers, 0), lag=add(slots, 1))
    assert all(np.isfinite(v).all() for v in out.values())
    return out
