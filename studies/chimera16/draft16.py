"""Associate one player's change in velocity with the nearest other player's prior velocity."""

import sys

import numpy as np
from adapter16 import run


def dot(a, b):
    return (a * b).sum(-1)


def step(h, t):
    # At time t the response interval has finished. Source selection stops at t-1.
    x = h[:, t - 1]
    pos = x[..., :3]
    lag = (pos - h[:, t - 2, :, :3]) / 120
    now = (h[:, t, :, :3] - pos) / 120
    live = x[..., 5] > 0
    ids = np.arange(10)
    same = ids[:, None] // 5 == ids // 5
    gap = pos[:, None] - pos[:, :, None]
    dist = np.linalg.norm(gap, axis=-1)
    a = np.deg2rad(x[..., 3])
    forward = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1)
    side = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)

    def local(v):
        return np.stack([dot(v, forward), dot(v, side), v[..., 2]], -1)

    rows = np.arange(len(h))[:, None]
    common = [local(lag), local((h[:, t - 2, :, :3] - h[:, t - 3, :, :3]) / 120), x[..., 10:13]]
    sources = [[], []]
    joined = [[], []]
    for group in (same & ~np.eye(10, dtype=bool), ~same):
        ok = group & live[:, None]
        first = np.where(ok, dist, np.inf).argmin(2)
        second = np.where(ok & (ids != first[..., None]), dist, np.inf).argmin(2)
        valid = (ok.sum(2) >= 2) & live
        delta = pos[rows, first] - pos
        d = np.linalg.norm(delta, axis=-1)
        near = np.exp(-d / 600)
        axis = delta / d.clip(min=1)[..., None]
        common.extend([local(axis) * valid[..., None], (near * valid)[..., None]])
        for k, index in enumerate((first, second)):
            v = lag[rows, index]
            sources[k].append(local(v) * (near * valid)[..., None])
            f = np.stack(
                [
                    near,
                    dot(forward, axis),
                    dot(lag, axis),
                    dot(now, axis),
                    dot(lag, v),
                    dot(now, v),
                    dot(now - lag, v) * near,
                ],
                -1,
            )
            joined[k].append(f * valid[..., None])
    return (
        np.concatenate(common, -1),
        [np.concatenate(s, -1) for s in sources],
        local(now),
        [np.concatenate(s, -1) for s in joined],
    )


def builder(h):
    values = [step(h, t)[3] for t in range(12, 17)]
    actual, peer = [np.stack(v, 1).astype(np.float32) for v in zip(*values, strict=True)]
    actual *= h[:, -5:, :, 5:6] > 0
    peer *= h[:, -5:, :, 5:6] > 0
    context = actual.copy()
    context.reshape(*actual.shape[:-1], 2, 7)[..., 4:] = 0
    np.testing.assert_array_equal(actual.reshape(-1, 7)[:, :4], peer.reshape(-1, 7)[:, :4])
    return dict(person=actual, peer=peer, event=context, empty=np.zeros_like(actual))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "draft")
