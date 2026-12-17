"""Follow an opponent after a rival switches alignment to someone else."""

import numpy as np
from firstrike16 import angles
from history16 import OUT
from social16 import peer_index
from sync16 import main


def eligible(h):
    live = h[:, -1, :, 5] > 0
    return np.where(live & (live.reshape(-1, 2, 5).sum(2) >= 2).all(1)[:, None])


def target(h, r, t):
    delay = np.load(OUT / "outcomes-local.npz")["damage"][r, t]
    return ((delay > 0) & (delay <= 128) & (h[r, -1, :, 5] > 0)).any(1).astype(float)


def batch(h, links, hits, r, t):
    prev, x = h[r, -2], h[r, -1]
    live = x[..., 5] > 0
    ids = np.arange(10)
    valid = live[:, None, :] & live[:, :, None] & (ids[:, None] // 5 != ids // 5)
    row = np.arange(len(t))
    dist, now = angles(x)
    _, past = angles(prev)
    now *= valid
    past *= valid

    def strongest(a):
        return (a.argmax(2)[..., None] == ids) & (a > 0.1)

    current = strongest(now)
    previous = strongest(past)
    idx = peer_index(live)
    shuffle = np.take_along_axis(previous, idx[..., None], axis=1)
    np.testing.assert_array_equal(shuffle.sum(1), previous.sum(1))
    near = np.exp(-dist[row, t] / 1000)
    speed = np.linalg.norm(x[..., :3] - prev[..., :3], axis=2) / 120
    fields = [
        x[row, t, 5] / 100,
        x[row, t, 7] / 5000,
        speed[row, t],
        x[row, t, 13],
        t >= 5,
        live.sum(1) / 10,
        valid[row, t].sum(1) / 5,
    ]
    old = previous[row, :, t]
    new = current[row, :, t]
    fields.extend([old.sum(1), new.sum(1)])
    for v in (
        near,
        now[row, t],
        past[row, t],
        now[row, :, t],
        past[row, :, t],
        now[row, t] * near,
        now[row, t] * now[row, :, t],
        links[r, t],
        links[r, :, t],
        hits[r, t],
        hits[r, :, t],
    ):
        z = v * valid[row, t]
        fields.extend([z.max(1), z.sum(1)])
    base = np.column_stack(fields).astype(np.float32)

    def moves(before):
        was = before[row, :, t]
        lost = was & ~new
        switch = lost & current.any(2)
        replace = (new & ~was).any(1)
        overlap = (current & (before.sum(1)[:, None, :] > before)).any(2)
        joined = switch & overlap
        f = [lost.sum(1), switch.sum(1), joined.sum(1), replace, replace * switch.any(1), replace * joined.any(1)]
        for cond in (switch, new & ~was):
            f.extend([(cond * now[row, t]).max(1), (cond * near).max(1), (cond * hits[r, t]).any(1)])
        return np.column_stack([base, *f]).astype(np.float32)

    return dict(base=base, actual=moves(previous), rotated=moves(shuffle))


if __name__ == "__main__":
    main(eligible, batch, target, "handover")
