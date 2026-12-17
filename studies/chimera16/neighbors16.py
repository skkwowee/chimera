"""Compare local, uniform and lagged behavior pooling over dynamic replay graphs."""

import sys

import numpy as np
import torch
from habit16 import Network as Habit
from social16 import main
from timing16 import pack as timing

PROFILE = "neighbors"
MODES = ("person", "peer", "uniform", "lag", "current", "winner")


def messages(pos, live, act):
    # Each row contains only information available at the end of its half-second interval.
    delta = pos[:, :, :, None, :] - pos[:, :, None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    proximity = np.exp(-distance / 600)
    side = np.arange(10) // 5
    same = side[:, None] == side[None, :]
    active = live[:, :, :, None] & live[:, :, None, :]
    out = []
    for weighted in (True, False):
        pieces = []
        for mask in [same & ~np.eye(10, dtype=bool), ~same]:
            edge = (active & mask).astype(np.float32)
            if weighted:
                edge *= proximity
            mass = edge.sum(-1, keepdims=True)
            p = edge / mass.clip(min=1e-12)
            pieces.append(p @ act)
        out.append(np.concatenate(pieces, axis=-1))
    return np.concatenate(out, axis=-1)


def pack(h, r):
    data = timing(h, r)[:, :, :140].reshape(-1, 10, 10, 14).transpose(0, 2, 1, 3)
    result = np.empty((len(h), 10, 10, 43), dtype=np.float32)
    for start in range(0, len(h), 512):
        ix = slice(start, start + 512)
        f = h[ix, -11:-1]
        live = f[:, :, :, 5] > 0
        # speed, turn, change in health, walking, crouching, airborne, one observed flag
        act = data[ix][:, :, :, [0, 1, 2, 7, 8, 9, 10]]
        msg = messages(f[:, :, :, :3], live, act)
        result[ix] = np.concatenate([data[ix], msg, live[:, :, :, None]], -1).transpose(0, 2, 1, 3)
    assert np.isfinite(result).all()
    return result.reshape(len(h), 10, -1)


class Network(Habit):
    def forward(self, c, z, a, idx, peer):
        n = len(c)
        cur, local, uniform, live = a[idx[:, -1]].reshape(n, 10, 10, 43).split([14, 14, 14, 1], 3)
        if self.mode == "uniform":
            local = uniform
        if self.mode == "lag":
            local = torch.cat([torch.zeros_like(local[:, :, :1]), local[:, :, :-1]], 2) * live
        if self.mode == "peer":
            local = local.gather(1, peer[:, :, None, None].expand_as(local))
        if self.mode == "current":
            local = local * 0
        return self.encode(c, z, torch.cat([cur, local, live], 3))


def check():
    rng = np.random.default_rng(1617)
    x = rng.normal(size=(4, 10, 10, 3)).astype(np.float32) * 300
    alive = rng.random((4, 10, 10)) > 0.35
    a = rng.normal(size=(4, 10, 10, 7)).astype(np.float32)
    m = messages(x, alive, a)
    assert (m[~alive] == 0).all()
    order = [4, 3, 2, 1, 0, 6, 7, 8, 9, 5]
    np.testing.assert_allclose(messages(x[:, :, order], alive[:, :, order], a[:, :, order]), m[:, :, order], atol=1e-6)
    a[:, :, 0] += 3
    np.testing.assert_allclose(m[:, :, 0], messages(x, alive, a)[:, :, 0])
    print("Verified inactive masks, permutation and no self edges")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
