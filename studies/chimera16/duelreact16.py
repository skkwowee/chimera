"""Test historical injury links and actions after a discharge or injury."""

import numpy as np
from firstrike16 import angles
from history16 import DEST, OUT
from social16 import peer_index


def variants_for(h, base, own):
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].astype(bool)
    shots = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    i, j = np.indices((5, 5)).reshape(2, 25)
    src = np.stack([i, j + 5])
    dst = src[::-1]
    r = np.arange(len(h))[:, None, None]

    def pack(x):
        return x[r, src, dst]

    def actor(x):
        return x[r, src]

    def response(t):
        delta = h[:, t, :, None, :2] - h[:, t, None, :, :2]
        step = h[:, t + 1, :, :2] - h[:, t, :, :2]
        lateral = abs(delta[..., 0] * step[:, :, None, 1] - delta[..., 1] * step[:, :, None, 0]) / np.linalg.norm(
            delta, axis=-1
        ).clip(min=1)
        return pack(lateral) / 125, pack(angles(h[:, t + 1])[1] - angles(h[:, t])[1])

    move, turn = response(-2)
    before, oldturn = response(-4)

    def build(t, swap=False, prior=False):
        current = hit[:, t]
        source = peer[:, dst] if swap else dst
        received = current[r, source, src]
        dealt = current[r, src, source]
        hurt = actor(current.any(1))
        fired = actor(shots[:, t])
        clean = fired & ~actor(current.any(2))
        motion, aim = (before, oldturn) if prior else (move, turn)
        return np.stack(
            [
                hurt,
                actor(current.any(2)),
                fired,
                received,
                dealt,
                clean,
                received * aim,
                received * motion,
                hurt * motion,
                clean * motion,
                clean * aim,
                received * actor(shots[:, -1]),
                clean * actor(shots[:, -1]),
            ],
            -1,
        ).astype("f")

    full = build(-2)
    swapped = build(-2, swap=True)
    mask = live[:, dst]
    np.testing.assert_array_equal(
        (full[..., 3:5] * mask[..., None]).sum(2), (swapped[..., 3:5] * mask[..., None]).sum(2)
    )
    return [
        (name, base, np.concatenate([own, z], -1), 0.4)
        for name, z in [
            ("actual", full),
            ("swap", swapped),
            ("before", build(-2, prior=True)),
            ("older", build(-4)),
            ("blank", np.zeros_like(full)),
        ]
    ]


def injury_variants(h, base, own):
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].astype(bool)
    peer = peer_index(h[:, -1, :, 5] > 0)
    i, j = np.indices((5, 5)).reshape(2, 25)
    src = np.stack([i, j + 5])
    dst = src[::-1]
    r = np.arange(len(h))[:, None, None]

    def make(receiver, enemy):
        recent = hit[:, ::-1].transpose(0, 3, 2, 1)
        return np.concatenate([recent.any(2)[r, receiver], recent[r, receiver, enemy]], -1).astype("f")

    full = make(src, dst)
    return [
        (name, base, np.concatenate([own, z], -1), 0.4)
        for name, z in [
            ("actual", full),
            ("swap", make(src, peer[:, dst])),
            ("peer", make(peer[:, src], dst)),
            ("pooled", np.repeat(full.reshape(*full.shape[:-1], 2, 4).mean(-1), 4, axis=-1)),
            ("blank", np.zeros_like(full)),
        ]
    ]
