"""Pre-kill motion toward a future trade lane. Development only."""

from functools import partial

import numpy as np
from worldkillrays16 import elapsed, paths, rays
from worldkillrhythm16 import main, pose, rhythm, trigger


def prepare(d, r, q, tick, current, prior, past, *args, extension=None, detailed=False, capture=False):
    frame, age = elapsed(d, r, tick)
    return rhythm(
        d,
        r,
        q,
        tick,
        current,
        prior,
        past,
        *args,
        extension=partial(access, frame, age, prior, past, extension=extension, detailed=detailed, capture=capture),
    )


def access(
    frame,
    age,
    prior,
    past,
    q,
    current,
    matched,
    peer,
    u,
    i,
    j,
    players,
    lag,
    bolt,
    rifle,
    features,
    context,
    *,
    extension=None,
    detailed=False,
    capture=False,
):
    base = features["family"]
    wall, smoke = rays(frame, current, age / 64)
    available = matched[u] & ~wall[u, i, j] & ~smoke[u, i, j] & (current[u, i, 14] < 0.1)
    assert not base[available, 17].any()
    # paths expects a 16-tick displacement. Use only observed pre-trigger velocities.
    delta = prior[:, :, :2] - past[:, :, :2]
    valid = (
        matched[:, None] & players & (past[:, :, 5] > 0) & (prior[:, :, 5] > 0) & (np.linalg.norm(delta, axis=2) < 100)
    )
    origin = current.copy()
    origin[:, :, :2] -= delta * (16 / 15) * valid[:, :, None]
    offsets = None
    if capture:
        assert not detailed and extension is not None
        offsets = np.full((len(q), 10, 5, 3, 3), np.nan, dtype=current.dtype)
        extension = partial(extension, current, prior, past, offsets)
    row, a, b, options = paths(frame, current, origin, detailed=detailed, offsets=offsets)
    idx = np.full(wall.shape, -1)
    idx[row, a, b] = np.arange(len(row))
    edge = idx[u, i, j]
    assert (edge >= 0).all()
    possible = available & valid[u, i]
    # Only move the prospective shooter. Ignore future changes in utility.
    grid = options[edge, :, :, 0] & possible[:, None, None]
    if detailed:
        assert extension is not None
        grid = grid[:, :5][:, :, [1, 3, 7]]
    trade = base[:, 7] > 0
    for mode in range(5):
        hit = grid[:, mode].any(1) & trade
        print(
            "trade candidate mode, edges, reads, cumulative reads at 16/32/64 ticks",
            mode,
            hit.sum(),
            len(np.unique(u[hit])),
            *[len(np.unique(u[trade & grid[:, mode, :n].any(1)])) for n in (1, 2, 3)],
            flush=True,
        )
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "family")}
    corner = grid[:, 3:].any(1).mean(1)
    speed = np.linalg.norm(delta[u, i], axis=1) / 60 * possible
    if extension is not None:
        return extension(bank, context, possible, corner, speed, idx, u, i, j, peer, options, grid)
    common = np.c_[base, possible, corner, speed]

    def encode(x):
        return np.c_[common, x, x * base[:, 19]]

    fwd, rev, swap = grid[:, :3].mean(2).T
    bank.update(
        corner=common,
        access=encode(fwd),
        reverse=encode(rev),
        swap=encode(swap),
        trade=encode(fwd * trade),
        early=encode(grid[:, 0, 0]),
        late=encode(grid[:, 0, -1]),
    )
    tests = [("access", k) for k in ("family", "corner", "reverse", "swap", "trade", "early", "late")] + [
        ("trade", "corner"),
        ("trade", "family"),
        ("corner", "family"),
    ]
    values = [("access", "direct"), ("access", "family"), ("trade", "direct")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(partial(trigger, pose=partial(pose, history=True, extension=prepare), output="worldkillaccess16"), edges=True)
