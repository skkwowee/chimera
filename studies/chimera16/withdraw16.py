"""Test whether retreat after a plant is more informative for particular equipment holders."""

import sys

import numpy as np
from adapter16 import run
from converge16 import builder as convergence
from history16 import DEST, OUT
from social16 import peer_index


def builder(h):
    common = convergence(h)["event"][..., :7]
    clock = np.load(DEST / "clock_local.npy")
    age = clock[:, 0, None] - np.arange(4, -1, -1) * 0.5
    x = h[:, -5:]
    live = x[..., 5] > 0
    eligible = live & (np.arange(10) >= 5) & (age[..., None] >= 2) & (x[..., 13] > 0)
    pos = h[:, -9:, :, :3]
    dist = np.linalg.norm(pos - clock[:, None, None, 1:], axis=-1)
    change = np.diff(dist, axis=1)
    prior = (dist[:, 2:-2] - dist[:, :-4]) / 400
    current = (dist[:, 4:] - dist[:, 2:-2]) / 400
    net = (prior + current) / 2
    outward = sum((change[:, k : k + 5] > 15).astype(float) for k in range(4)) / 4
    prior *= eligible
    others = (prior.sum(2, keepdims=True) - prior) / (eligible.sum(2, keepdims=True) - 1).clip(min=1)
    value = x[..., 7] / 5000
    awp = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -5:, :, 6]
    idx = peer_index(eligible.reshape(-1, 10)).reshape(live.shape)

    def join(v, a):
        motion = np.stack([net, outward, current, others, current * others, v * net, a * net], -1)
        return np.concatenate([common, motion * eligible[..., None]], -1).astype(np.float32)

    person = join(value, awp)
    peer = join(np.take_along_axis(value, idx, axis=2), np.take_along_axis(awp, idx, axis=2))
    assert np.array_equal(person[..., :12], peer[..., :12])
    return dict(person=person, peer=peer, event=join(value * 0, awp * 0), empty=np.zeros_like(person))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "withdraw")
