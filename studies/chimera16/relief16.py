"""From a damaged player's perspective, measure how both sides move after a hit."""

import sys

import numpy as np
from adapter16 import run
from social16 import peer_index


def support(h):
    n = len(h)
    ids = np.arange(10)
    rows = np.arange(n)[:, None]
    same = ids[:, None] // 5 == ids[None, :] // 5
    loss = h[:, :-1, :, 5] - h[:, 1:, :, 5]
    out = np.zeros((n, 5, 10, 14), np.float32)
    for stop in range(12, 17):
        # Require at least one subsequent observed half-second after the most recent hit.
        hit = np.where(loss[:, :stop] > 0, np.arange(1, stop + 1)[None, :, None], 0).max(1)
        ok = (hit > 0) & (hit < stop) & (h[:, stop, :, 5] > 0)
        site = h[rows, hit, ids, :3]
        start = h[rows, hit]
        end = h[:, stop]
        before = np.linalg.norm(start[..., :3] - site[:, :, None], axis=-1)
        after = np.linalg.norm(end[:, None, :, :3] - site[:, :, None], axis=-1)
        active = (start[..., 5] > 0) & (end[:, None, :, 5] > 0)
        move = (np.exp(-after / 600) - np.exp(-before / 600)) * active
        raw = out[:, stop - 12]
        raw[..., 0] = loss[rows, hit - 1, ids] / 100
        raw[..., 1] = (stop - hit) / 16
        raw[..., 2] = (h[:, 0, :, 5] - end[..., 5]) / 100
        raw[..., 3] = np.linalg.norm(end[..., :3] - site, axis=-1) / 1500
        for k, mask in enumerate((same & ~np.eye(10, dtype=bool), ~same)):
            then = np.exp(-before / 600) * mask * (start[..., 5] > 0)
            shift = move * mask
            raw[..., 4 + 2 * k] = then.max(2)
            raw[..., 5 + 2 * k] = then.sum(2) / 5
            raw[..., 8 + 3 * k] = shift.max(2)
            raw[..., 9 + 3 * k] = shift.min(2)
            raw[..., 10 + 3 * k] = shift.sum(2) / 5
        raw *= ok[..., None]
    return out.clip(-4, 4)


def features(h):
    z = np.concatenate([support(h[i : i + 512]) for i in range(0, len(h), 512)])
    peer = peer_index(h[:, -1, :, 5] > 0)
    swapped = z.copy()
    swapped[..., 8:] = np.take_along_axis(z[..., 8:], peer[:, None, :, None], axis=2)
    np.testing.assert_allclose(z.reshape(-1, 2, 5, 14).sum(2), swapped.reshape(-1, 2, 5, 14).sum(2), atol=1e-6)
    event = z.copy()
    event[..., 8:] = 0
    return dict(person=z, peer=swapped, event=event, empty=z * 0)


def check():
    h = np.zeros((2, 17, 10, 14))
    h[..., 5] = 100
    h[:, :, 1, 0] = 600
    h[:, 12:, 0, 5] = 50
    h[:, 13:, 1, 0] = 0
    h[:, 13:, 5, 0] = 600
    z = support(h)
    assert not z[:, 0].any() and not z[:, :, 1:].any()
    np.testing.assert_allclose(z[:, 1, 0, 8], 1 - np.exp(-1))
    np.testing.assert_allclose(z[:, 1, 0, 12], np.exp(-1) - 1)
    h[:, 14:] = 0
    np.testing.assert_array_equal(support(h)[:, :2], z[:, :2])
    print("Verified response timing, side separation and prefix")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    run("--test" in sys.argv, "--maps" in sys.argv, features)
