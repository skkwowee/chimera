"""Estimate changes of movement relative to facing direction and constant velocity."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from social16 import main
from timing16 import pack as timing

PROFILE = "kinetic"
MODES = ("person", "peer", "orientation", "inertia", "current", "winner")


def local(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0], v[..., 2]], -1)


def motion(h):
    f = h[:, -12:]
    live = f[:, 1:-1, :, 5] > 0
    pos = f[:, :, :, :3]
    delta = np.diff(pos, axis=1) / 100
    old, now = delta[:, :-1], delta[:, 1:]
    yaw = np.deg2rad(f[:, :, :, 3])
    turn = np.diff(yaw, axis=1)[:, 1:]
    pitch = f[:, 1:-1, :, 4] / 90
    facing = local(now, yaw[:, 1:-1])
    heading = np.arctan2(old[..., 1], old[..., 0])
    # Horizontal direction is undefined at rest, so drop that projection.
    moving = np.linalg.norm(old[..., :2], axis=-1) > 0.01
    projection = local(now, heading)[..., :2] * moving[..., None]
    err = now - old
    impulse = local(err, yaw[:, 1:-1])
    speed = np.linalg.norm(now, axis=-1)
    change = speed - np.linalg.norm(old, axis=-1)
    residual = np.linalg.norm(err, axis=-1)
    x = np.concatenate(
        [
            facing,
            np.stack([np.sin(turn), np.cos(turn), pitch, np.diff(f[:, :, :, 4], axis=1)[:, 1:] / 90], -1),
            impulse,
            projection,
            np.stack([change, residual, moving], -1),
        ],
        -1,
    )
    return (np.clip(x, -4, 4) * live[..., None]).transpose(0, 2, 1, 3).astype(np.float32)


def pack(h, r):
    current = timing(h, r)[:, :, :140]
    extra = motion(h)
    assert extra.shape == (len(h), 10, 10, 15) and np.isfinite(extra).all()
    return np.concatenate([current, extra.reshape(len(h), 10, 150)], 2)


class Network(Habit):
    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, v = a[idx[:, -1]].split([140, 150], 2)
        v = v.reshape(n, 10, 10, 15)
        if self.mode == "peer":
            v = v.gather(1, peer[:, :, None, None].expand_as(v))
        if self.mode == "orientation":
            v = torch.cat([v[:, :, :, :7], torch.zeros_like(v[:, :, :, 7:])], 3)
        if self.mode == "inertia":
            v = torch.cat([torch.zeros_like(v[:, :, :, :7]), v[:, :, :, 7:]], 3)
        if self.mode == "current":
            v = v * 0
        return self.encode(c, z, torch.cat([cur.reshape(n, 10, 10, 14), v], 3))


def check():
    rng = np.random.default_rng(1609)
    h = rng.normal(size=(8, 17, 10, 14))
    h[:, :, :, 5] = 100
    h[:, :, :, :3] *= 80
    h[:, :, :, 3] *= 120
    shifted = h.copy()
    shifted[:, :, :, :3] = local(h[:, :, :, :3], np.pi / 3) + [40, 70, 13]
    shifted[:, :, :, 3] -= 60
    np.testing.assert_allclose(motion(h), motion(shifted), atol=1e-6)
    shifted = h.copy()
    shifted[:, -1] = 0
    np.testing.assert_array_equal(motion(h)[:, :, :-1], motion(shifted)[:, :, :-1])
    h[:, :, :, :3] = np.arange(17)[None, :, None, None] * np.array([10, 20, 2])
    np.testing.assert_allclose(motion(h)[:, :, :, [7, 8, 9, 12, 13]], 0, atol=1e-6)
    print("Verified rigid transformations, prefix isolation and constant velocity")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
