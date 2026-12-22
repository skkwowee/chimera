"""Iolite. One second of ten-player context ending at the read.

Dahlia samples through the +32 tick decision only. Use the oldest pose
for motion, then seven intervals. The first is 16 ticks, others eight.
Include reported step or firearm events by source, and opposing firearm
HP given and taken. Trace all living players at each sample. Visibility
is a camera, map, smoke and flash estimate. Hearing is unknown.
Original slot order in this cache. No later labels. Development only.
"""

import numpy as np
from anatasebank16 import BANK, OUT, load, tracks
from benitoiterays16 import RAYS
from history16 import development
from perception16 import frame
from recoverfield16 import rays

PREFIX = OUT / "iolitegrid-dev-local.npz"
LAG = np.array([-64, -48, -40, -32, -24, -16, -8, 0])


def build(z):
    e, log = load()
    idx = {(r, t): i for i, (r, t) in enumerate(zip(e["r"], e["tick"], strict=True))}
    rows = [idx[r, t - 32] for r, t in zip(z["r"], z["tick"], strict=True)]
    keys, keep, rev = np.unique(rows, return_index=True, return_inverse=True)
    x = tracks(e)[keys, :8]
    n = len(x)
    order = z["order"]
    for k, t in enumerate([3, 5, 7]):
        np.testing.assert_array_equal(z["pos"][:, k], x[rev[:, None], t, order])
    r = z["r"][keep]
    tick = z["tick"][keep]
    clock = z["time"][keep, None] + LAG[None, 1:] / 64
    d = development()[0].iloc[np.repeat(r, 7)].reset_index(drop=True)
    sample = x[:, 1:].reshape(n * 7, 10, -1)
    wall, veil = rays(d, sample, clock.ravel())
    screen = []
    for a in range(0, len(sample), 8000):
        v = sample[a : a + 8000]
        screen.append(frame(v, v[:, :, 10] > 0)[1] & (v[:, :, 14, None] <= 0))
    open_line = (wall & ~veil).reshape(n, 7, 10, 10)
    view = np.concatenate(screen, 0).reshape(n, 7, 10, 10) & open_line
    assert (view <= open_line).all()
    # Reproduce both opposing directions at the final clock.
    with np.load(RAYS) as f:
        a = f["rays"][..., 0, :]
        on = (a[..., 0] > 0) & (a[..., 1] == 0)
    v = open_line[rev[:, None, None], -1, order[:, :5, None], order[:, None, 5:]]
    u = open_line[rev[:, None, None], -1, order[:, None, 5:], order[:, :5, None]]
    diff = (v != on[:, 0]).sum() + (u != on[:, 1]).sum()
    print("clocks, line differences", n, diff, flush=True)
    assert diff < 100
    start = np.searchsorted(log[:, 0], r)
    stop = np.searchsorted(log[:, 0], r + 1)
    events = np.zeros((n, 7, 10, 4), bool)
    for i, (l, h) in enumerate(zip(start, stop, strict=True)):
        _, t, s, v, gun, kind, hp = log[l:h].T
        at = np.searchsorted(LAG, t - tick[i]) - 1
        valid = (at >= 0) & (at < 7) & (s >= 0)
        hurt = (kind == 0) & (gun == 1) & (v >= 0) & (s // 5 != v // 5) & (hp > 0)
        for k, mask in enumerate(((kind == 3), (kind == 2) & (gun == 1), hurt, hurt)):
            use = valid & mask
            events[i, at[use], (v if k == 3 else s)[use], k] = True
    print(events.sum((0, 1, 2)), view.sum(), flush=True)
    return dict(r=z["r"], tick=z["tick"], index=rev, pos=x, events=events, view=view, light=open_line)


if __name__ == "__main__":
    with np.load(BANK) as f:
        z = dict(f)
    np.savez_compressed(PREFIX, **build(z))
