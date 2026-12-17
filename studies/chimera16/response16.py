"""Measure movement after other players lose health, using only preceding events."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from social16 import main
from timing16 import pack as timing

PROFILE = "response"
MODES = ("person", "peer", "ally", "enemy", "current", "winner")


def response(h, phase="after", sources=None):
    assert phase in ("after", "static", "previous")
    n = len(h)
    x = np.zeros((n, 10, 10, 15), np.float32)
    loss = h[:, :-1, :, 5] - h[:, 1:, :, 5]
    ids = np.arange(10)
    same = ids[:, None] // 5 == ids[None, :] // 5
    rows = np.arange(n)[:, None]
    for i in range(6, 16):
        start = h[:, i, :, :3]
        # Select the same event for each control. Change only the receiver measurement.
        stop = i + int(phase == "after")
        end = h[:, stop, :, :3]
        origin = h[:, i - 1, :, :3] if phase == "previous" else start
        active = (h[:, i + 1, :, 5] > 0) & (h[:, i, :, 5] > 0)
        x[:, :, i - 6, 14] = active
        # Most recent damage to each other player in the preceding three seconds.
        age = np.where(loss[:, i - 6 : i] > 0, np.arange(5, -1, -1)[None, :, None], 6).min(1)
        step = i - 1 - np.minimum(age, 5)
        site = h[rows, step, ids, :3]
        before = np.linalg.norm(site[:, None] - start[:, :, None], axis=-1)
        for k, mask in enumerate((same & ~np.eye(10, dtype=bool), ~same)):
            valid = (age[:, None] < 6) & mask
            cost = np.where(valid, age[:, None] + 0.5 * before / (1 + before), 10.0)
            j = cost.argmin(2)
            if sources is not None:
                sources[:, :, i - 6, k] = np.where(active & valid.any(2), j, -1)
            t = step[rows, j]
            target = site[rows, j]
            away = target - end
            d = np.linalg.norm(away, axis=-1)
            a = np.deg2rad(h[:, stop, :, 3])
            facing = (away[:, :, 0] * np.cos(a) + away[:, :, 1] * np.sin(a)) / np.maximum(
                1, np.linalg.norm(away[:, :, :2], axis=-1)
            )
            feat = np.stack(
                [
                    np.ones_like(d),
                    age[rows, j] / 6,
                    loss[rows, t, j] / 100,
                    h[rows, t + 1, j, 5] <= 0,
                    np.exp(-d / 600),
                    (np.linalg.norm(target - origin, axis=-1) - d) / 100,
                    facing,
                ],
                2,
            )
            x[:, :, i - 6, k * 7 : k * 7 + 7] = np.where((active & valid.any(2))[:, :, None], np.clip(feat, -4, 4), 0)
    return x


def pack(h, r):
    current = timing(h, r)[:, :, :140]
    extra = response(h)
    assert np.isfinite(extra).all()
    return np.concatenate([current, extra.reshape(len(h), 10, 150)], 2)


class Network(Habit):
    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, v = a[idx[:, -1]].split([140, 150], 2)
        v = v.reshape(n, 10, 10, 15)
        if self.mode == "peer":
            v = v.gather(1, peer[:, :, None, None].expand_as(v))
        if self.mode == "ally":
            v = torch.cat([v[:, :, :, :7], torch.zeros_like(v[:, :, :, 7:14]), v[:, :, :, 14:]], 3)
        if self.mode == "enemy":
            v = torch.cat([torch.zeros_like(v[:, :, :, :7]), v[:, :, :, 7:]], 3)
        if self.mode == "current":
            v = torch.cat([v[:, :, :, :14] * 0, v[:, :, :, 14:]], 3)
        return self.encode(c, z, torch.cat([cur.reshape(n, 10, 10, 14), v], 3))


def check():
    h = np.zeros((2, 17, 10, 14))
    h[:, :, :, 5] = 100
    h[:, 6:, 1, 5] = 0
    h[:, :, :, 0] = np.arange(10) * 100
    h[:, 7, 0, 0] = 50
    v = response(h)
    np.testing.assert_allclose(v[0, 0, 0, :7], [1, 0, 1, 1, np.exp(-50 / 600), 0.5, 1])
    assert not v[:, 1].any() and not v[:, :, 6:, :14].any()
    assert v[0, 5, 0, 7] == 1 and v[0, 5, 0, 0] == 0
    h[:, 7:, 2, 5] = 45
    np.testing.assert_array_equal(v[:, :, 0], response(h)[:, :, 0])
    h[:, :, 1, 5] = 100
    assert not response(h)[:, 2, :, :14].any()
    print("Verified event timing, side, approach, expiration and self exclusion")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
