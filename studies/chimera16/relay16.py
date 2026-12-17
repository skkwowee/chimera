"""Measure ordered action-response pairs against the mean over source permutations."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from social16 import main
from timing16 import pack as timing

PROFILE = "relay"
MODES = ("person", "peer", "exchange", "delayed", "current", "winner")


def pairs(h, lag=1, exchange=False):
    # Source motion ends at i+1-lag. Receiver motion starts at i.
    out = np.zeros((len(h), 10, 10, 14), np.float32)
    ids = np.arange(10)
    team = ids[:, None] // 5 == ids[None, :] // 5
    pos = h[:, :, :, :3]
    live = h[:, :, :, 5] > 0
    delta = np.diff(pos, axis=1)
    speed = np.linalg.norm(delta, axis=-1) / 100
    turn = np.abs((np.diff(h[:, :, :, 3], axis=1) + 180) % 360 - 180) / 90
    for i in range(6, 16):
        j = i - lag
        # Use geometry just before the initiating action, even for a lethal event.
        offset = pos[:, None, j] - pos[:, i, :, None]
        d = np.linalg.norm(offset, axis=-1)
        near = np.exp(-d / 600)
        direction = offset / np.maximum(d[..., None], 1)
        approach = (direction * delta[:, i, :, None]).sum(-1) / 100

        def look(t, direction=direction):
            yaw = np.deg2rad(h[:, t, :, 3, None])
            return direction[..., 0] * np.cos(yaw) + direction[..., 1] * np.sin(yaw)

        gain = look(i + 1) - look(i)
        accel = (speed[:, i] - speed[:, i - 1])[:, :, None]
        facing = turn[:, i, :, None]
        loss = (h[:, j, :, 5] - h[:, j + 1, :, 5]) / 100
        actions = np.stack([speed[:, j] * (live[:, j + 1]), turn[:, j] * (live[:, j + 1]), loss], -1).clip(0, 3)
        for k, mask in enumerate((team & (ids[:, None] != ids[None, :]), ~team)):
            valid = mask & live[:, j, None, :] & live[:, i + 1, :, None] & live[:, i, :, None]
            count = valid.sum(-1, keepdims=True).clip(min=1)
            src = actions[:, None]
            if exchange:
                # All features are linear in source actions, so this is the exact permutation mean.
                src = (src * valid[..., None]).sum(2, keepdims=True) / count[..., None]
            m, t, l = np.moveaxis(np.broadcast_to(src, (*valid.shape, 3)), -1, 0)
            products = np.stack([m * approach, m * accel, t * facing, t * gain, l * approach, l * gain, l * facing], -1)
            out[:, :, i - 6, 7 * k : 7 * k + 7] = (products * (near * valid)[..., None]).sum(2) / count
    return out.clip(-4, 4)


def pack(h, r):
    chunks = []
    for start in range(0, len(h), 1024):
        f = h[start : start + 1024]
        chunks.append(np.concatenate([pairs(f), pairs(f, exchange=True), pairs(f, lag=4)], -1))
    data = np.concatenate(chunks).reshape(len(h), 10, 420)
    assert np.isfinite(data).all()
    return np.concatenate([timing(h, r)[:, :, :140], data], 2)


class Network(Habit):
    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, v = a[idx[:, -1]].split([140, 420], 2)
        v = v.reshape(n, 10, 10, 3, 14)[:, :, :, {"exchange": 1, "delayed": 2}.get(self.mode, 0)]
        if self.mode == "peer":
            v = v.gather(1, peer[:, :, None, None].expand_as(v))
        if self.mode == "current":
            v = v * 0
        return self.encode(c, z, torch.cat([cur.reshape(n, 10, 10, 14), v, v[:, :, :, :1] * 0], 3))


def check():
    h = np.zeros((1, 17, 10, 14))
    h[:, :, :, 5] = 100
    h[:, :, 1, 0] = 100
    h[:, 6:, 1, 5] = 50
    h[:, 7:, 0, 0] = 50
    v = pairs(h)
    np.testing.assert_allclose(v[0, 0, 0, 4], 0.5 * 0.5 * np.exp(-100 / 600) / 4)
    assert not v[0, 0, 0, 7:].any() and not v[0, 1].any()
    np.testing.assert_allclose(pairs(h, exchange=True)[0, 0, 0, 4], v[0, 0, 0, 4] / 4)
    h[:, 7:, 2, 5] = 0
    np.testing.assert_array_equal(v[:, :, 0], pairs(h)[:, :, 0])
    h[:, 8:] = 0
    np.testing.assert_array_equal(v[:, :, 0], pairs(h)[:, :, 0])
    print("Verified direction, source exchange, no self effect and prefix")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
