"""Forecast from postplant motion relative to the most rapidly approaching defender."""

import sys

import numpy as np
from adapter16 import run
from history16 import DEST, OUT
from social16 import peer_index


def builder(h):
    x = h[:, -5:]
    live = x[..., 5] > 0
    clock = np.load(DEST / "clock_local.npy")
    elapsed = clock[:, 0, None] - np.arange(4, -1, -1) * 0.5
    active = (elapsed >= 0) & (x[:, :, 0, 13] > 0)
    assert np.array_equal(active, (clock[:, 1:] != 0).any(1)[:, None] & (elapsed >= 0))
    pos = x[..., :3]
    old = h[:, -6:-1, :, :3]
    bomb = clock[:, None, None, 1:]
    dist = np.linalg.norm(pos - bomb, axis=-1)
    near = np.exp(-dist / 600)
    prev = np.linalg.norm(old - bomb, axis=-1)
    approach = (prev - dist) / 120
    lag = (np.linalg.norm(h[:, -7:-2, :, :3] - bomb, axis=-1) - prev) / 120
    # Pick a reference from prior motion, before measuring the response.
    valid = live & (np.arange(10) >= 5) & (elapsed[..., None] >= 1)
    focus = np.where(valid, lag * np.exp(-prev / 600), -np.inf).argmax(2)
    leader = (np.arange(10) == focus[..., None]) & valid
    moving = pos - old
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(3, 0, 1, 2)
    look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    delta = (leader[..., None] * old).sum(2, keepdims=True) - old
    unit = delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(min=1)
    intensity = (lag * leader).sum(-1, keepdims=True)
    mask = active[..., None] & live
    kits = np.load(OUT / "kits-local.npy", mmap_mode="r")[:, -5:]
    common = (
        np.stack(np.broadcast_arrays(elapsed[..., None] / 40, near, approach, kits, near * kits, leader, intensity), -1)
        * mask[..., None]
    )
    # Both previous and current movement intervals must be postplant.
    eligible = mask & ~leader & (elapsed[..., None] >= 1) & valid.any(-1, keepdims=True)
    aim = (unit * look).sum(-1)
    toward = (unit * moving).sum(-1) / 120
    rel = (
        np.stack(
            [
                toward,
                aim,
                intensity * aim,
                intensity * toward,
                intensity * approach,
                approach - lag,
                near * (approach - lag),
            ],
            -1,
        )
        * eligible[..., None]
    )
    idx = peer_index(eligible.reshape(-1, 10)).reshape(live.shape)
    peer = np.take_along_axis(rel, idx[..., None], axis=2)
    np.testing.assert_allclose(peer.reshape(-1, 2, 5, 7).sum(2), rel.reshape(-1, 2, 5, 7).sum(2), atol=2e-6)

    def join(r):
        return np.concatenate([common, r], axis=-1).astype(np.float32)

    person = join(rel)
    assert not person[~active].any() and np.isfinite(person).all()
    return dict(person=person, peer=join(peer), event=join(rel * 0), empty=np.zeros_like(person))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "converge")
