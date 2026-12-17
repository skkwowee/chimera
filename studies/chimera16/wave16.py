"""Measure the order of turns and changes of pace after replay flag onsets."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from history16 import DEST
from response16 import pack as damage
from social16 import main

PROFILE = "wave"
MODES = ("person", "peer", "spotted", "flash", "current", "winner")


def waves(h, flags):
    live = h[..., 5] > 0
    on = (flags[..., :2] > 0) & live[..., None]
    rise = on[:, 1:] & ~on[:, :-1]
    speed = np.linalg.norm(np.diff(h[..., :3], axis=1), axis=-1) / 100
    turn = np.abs((np.diff(h[..., 3], axis=1) + 180) % 360 - 180)
    change = (turn[:, 1:] >= 30) | (np.abs(np.diff(speed, axis=1)) >= 0.5)
    change &= live[:, 2:] & live[:, 1:-1]
    out = np.zeros((len(h), 10, 10, 2, 2, 5), np.float32)
    ids = np.arange(10)
    same = ids[:, None] // 5 == ids[None, :] // 5
    for t in range(6, 16):
        # Find the most recent rising edge for each cue, excluding self.
        age = np.where(rise[:, t - 6 : t], np.arange(5, -1, -1)[None, :, None, None], 6).min(1)
        for k, mask in enumerate((same & ~np.eye(10, dtype=bool), ~same)):
            last = np.where(mask[None, :, :, None], age[:, None], 6).min(2)
            eligible = (last < 6) & live[:, t + 1, :, None]
            # For the same event time, compare response order among currently active teammates.
            recent = change[:, t - 6 : t].transpose(0, 2, 1)
            first = np.where(recent[:, :, None, :] & (np.arange(5, -1, -1) <= last[..., None]), np.arange(6), 6).min(-1)
            valid = (first < 6) & eligible
            earlier = (
                (first[:, None] < first[:, :, None])
                & valid[:, None]
                & same[None, :, :, None]
                & (last[:, None] == last[:, :, None])
            )
            out[:, :, t - 6, :, k, :] = (
                np.stack([eligible, last / 6, valid, (first == 5), earlier.sum(2) / 4], -1) * eligible[..., None]
            )
    return out


def pack(h, r):
    flags = np.load(DEST / "observed_local.npy", mmap_mode="r")
    assert flags.shape[:3] == h.shape[:3]
    z = np.concatenate([waves(h[i : i + 1024], flags[i : i + 1024]) for i in range(0, len(h), 1024)])
    return np.concatenate([damage(h, r), z.reshape(len(h), 10, 200)], 2)


class Network(Habit):
    def __init__(self, n, width, mode):
        super().__init__(n, width, mode)
        self.encoder = torch.nn.GRU(49, 24, batch_first=True)

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, x, v = a[idx[:, -1]].split([140, 150, 200], 2)
        v = v.reshape(n, 10, 10, 20)
        if self.mode == "peer":
            v = v.gather(1, peer[:, :, None, None].expand_as(v))
        if self.mode == "spotted":
            v = torch.cat([v[..., :10], v[..., 10:] * 0], 3)
        if self.mode == "flash":
            v = torch.cat([v[..., :10] * 0, v[..., 10:]], 3)
        if self.mode == "current":
            v = v * 0
        return self.encode(c, z, torch.cat([cur.reshape(n, 10, 10, 14), x.reshape(n, 10, 10, 15), v], 3))


def check():
    h = np.zeros((1, 17, 10, 14))
    h[..., 5] = 100
    flags = np.zeros((1, 17, 10, 4))
    flags[:, 6:, 5, 0] = 1
    h[:, 7:, 0, 3] = 40
    h[:, 8:, 1, 3] = 45
    x = waves(h, flags)
    assert not x[:, :, :, 1].any() and not x[:, 5].any() and not x[:, :, 6:].any()
    np.testing.assert_allclose(x[0, 0, 0, 0, 1], [1, 0, 1, 1, 0])
    np.testing.assert_allclose(x[0, 1, 1, 0, 1], [1, 1 / 6, 1, 1, 0.25])
    flags[:, 8:, 2, 1] = 1
    np.testing.assert_array_equal(x[:, :, :2], waves(h, flags)[:, :, :2])
    print("Verified cue onset, expiration, ordering, side, prefix and self exclusion")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
