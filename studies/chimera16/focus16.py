"""Test reciprocal attention and teammate coverage at every live opposing pair."""

import sys

import numpy as np
from adapter16 import run
from social16 import peer_index


def frame(x):
    live = x[..., 5] > 0
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    diff = x[:, None, :, :3] - x[:, :, None, :3]
    dist = np.linalg.norm(diff, axis=-1)
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    dot = (diff * view[:, :, None]).sum(-1) / dist.clip(min=1)
    aim = np.exp(30 * (dot.clip(-1, 1) - 1)) * valid
    incoming = aim.swapaxes(1, 2)
    near = np.exp(-dist / 1200)
    base = [aim.max(2), incoming.max(2), aim.sum(2), incoming.sum(2), (aim * near).max(2), (incoming * near).max(2)]
    # Each row is a focal player and each column an opposing player.
    help_aim = (aim.sum(1)[:, None, :] - aim).clip(0, 1)
    other_targets = (aim.sum(2)[:, None, :] - incoming).clip(0, 1)
    idx = peer_index(live)

    def joined(out, helping):
        values = [
            out * incoming,
            incoming * (1 - out),
            out * (1 - incoming),
            incoming * helping,
            incoming * (1 - helping),
            out * other_targets,
            out * helping,
            incoming * helping * (1 - out),
        ]
        return np.stack([v.max(2) for v in values], -1)

    true = joined(aim, help_aim)

    def rotate(m):
        z = np.take_along_axis(m, idx[:, None, :], 2)
        np.testing.assert_array_equal(np.sort(z, 2), np.sort(m, 2))
        return z

    peer = joined(rotate(aim), rotate(help_aim))
    return np.stack(base, -1), true, peer


def builder(h):
    base, true, peer = [
        np.stack(parts, 1).astype(np.float32) for parts in zip(*(frame(h[:, t]) for t in range(12, 17)), strict=True)
    ]
    person = np.concatenate([base, true], -1)
    assert np.isfinite(person).all() and not person[h[:, -5:, :, 5] <= 0].any()
    return dict(
        person=person,
        peer=np.concatenate([base, peer], -1),
        event=np.concatenate([base, true * 0], -1),
        empty=person * 0,
    )


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "focus")
