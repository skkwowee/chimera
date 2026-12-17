"""Can a teammate already facing a spotter predict the exposed player's risk?"""

import numpy as np
from history16 import OUT
from social16 import peer_index


def orientation(h, row, opponent, t, distance=True):
    x = h[row, t]
    off = h[row, t, opponent, :3][:, None] - x[..., :3]
    dist = np.linalg.norm(off, axis=2)
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    v = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    cosine = (v * off).sum(2) / dist.clip(min=1)
    return np.exp(30 * (cosine.clip(-1, 1) - 1) - (dist / 1800 if distance else 0))


def support(signals, live, h):
    link = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -1]
    row, source, target = np.where(link)
    assert live[row, source].all() and live[row, target].all()
    ids = np.arange(10)
    ally = live[row] & (ids // 5 == target[:, None] // 5) & (ids != target[:, None])
    rotated = peer_index(live)[row, source]
    timing = signals["timing"]

    def features(opponent):
        now = orientation(h, row, opponent, -1)
        change = now - orientation(h, row, opponent, -2)
        spotted = link[row, :, opponent]
        values = []
        for field in (spotted, now, change.clip(min=0)):
            out = np.zeros(live.shape)
            np.maximum.at(out, (row, target), (ally * field).max(1))
            assert not out[~timing[..., 0]].any()
            values.append(out)
        return np.stack(values, -1)

    actual = features(source)
    placebo = features(rotated)
    np.testing.assert_array_equal(actual[..., 0], (link.transpose(0, 2, 1) & (link.sum(1)[:, None, :] > link)).any(2))
    return dict(
        timing=timing,
        shared=np.dstack([timing, actual[..., 0]]),
        facing=np.dstack([timing, actual[..., 1:]]),
        combined=np.dstack([timing, actual]),
        rotated=np.dstack([timing, placebo]),
    )
