"""Test player motion relative to the carrier, keeping objective progress fixed."""

import sys

import numpy as np
from adapter16 import run
from history16 import OUT
from social16 import peer_index


def builder(h):
    x = h[:, -5:]
    live = x[..., 5] > 0
    carrying = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -5:, :, 0].astype(np.float32)
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:, -5:].astype(np.float32)
    assert (zone <= carrying).all()
    flag = zone.sum(2, keepdims=True)
    moving = x[..., :3] - h[:, -6:-1, :, :3]
    before = h[:, -6:-1, :, :3] - h[:, -7:-2, :, :3]
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(3, 0, 1, 2)
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)

    def get(v):
        return (v * carrying[..., None]).sum(2, keepdims=True)

    delta = get(x[..., :3]) - x[..., :3]
    dist = np.linalg.norm(delta, axis=-1)
    unit = delta / dist.clip(min=1)[..., None]
    has = carrying.sum(2, keepdims=True)
    common = np.stack(np.broadcast_arrays(carrying, zone, flag, has), -1)
    close = (moving * unit).sum(-1) / 120
    align = (moving * get(before)).sum(-1) / 14400
    near = np.exp(-dist / 600)
    aim = (facing * unit).sum(-1)
    relative = np.stack(
        [
            near,
            close,
            align,
            aim,
            (before * unit).sum(-1) / 120,
            near * close,
            near * aim,
            flag * close,
            flag * near,
            flag * aim,
        ],
        -1,
    )
    relative *= ((has > 0) & live & (carrying == 0))[..., None]
    # Exchange noncarriers only. Do not move the objective flag or the carrier.
    idx = peer_index((live & (carrying == 0)).reshape(-1, 10)).reshape(carrying.shape)
    rotated = np.take_along_axis(relative, idx[..., None], axis=2)
    np.testing.assert_allclose(relative.reshape(-1, 2, 5, 10).sum(2), rotated.reshape(-1, 2, 5, 10).sum(2), atol=2e-6)

    def combine(z):
        return np.concatenate([common, z], -1).astype(np.float32)

    person = combine(relative)
    return dict(person=person, peer=combine(rotated), event=combine(relative * 0), empty=np.zeros_like(person))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "ring")
