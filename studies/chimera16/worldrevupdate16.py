"""Quarter-second observations versus extrapolation on matched survivors. Development only."""

from functools import partial

import numpy as np
from gapcorner16 import paths
from worldrevenge16 import degrees, main, rays, rotate
from worldrevmove16 import study


def prepare(d, now, past, age, live, k, u, i, j, full, *, updated):
    n = len(d)
    offsets = np.zeros((n, 10, 5, 3, 3), dtype=now.dtype)
    e, a, b, _ = paths(d, now, past, offsets=offsets)
    np.testing.assert_array_equal([e, a, b], [u, i, j])
    peer = rotate(live)
    assert (peer[u, i] != i).all()
    turn = (now[:, :, 3:5] - past[:, :, 3:5] + 180) % 360 - 180
    delta = (updated[:, :, 3:5] - now[:, :, 3:5] + 180) % 360 - 180
    projected = now.copy()
    projected[:, :, :3] += offsets[:, :, 0, 0]

    def features(pose, angles, *, state=False):
        x = pose.copy()
        x[:, :, 3:5] = angles
        wall, smoke = rays(d, x, (age + 16) / 64)
        clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
        aim = np.exp(-degrees(x) / 16)
        near = np.exp(-np.linalg.norm(x[u, i, :3] - x[u, j, :3], axis=1) / 600)

        def attrs(a, b):
            return np.c_[clear[u, a, b], aim[u, a, b], clear[u, a, b] * aim[u, a, b]]

        z = np.c_[full, near, attrs(i, j), attrs(j, i)]
        if state:
            ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
            z = np.c_[z, x[u, i, 5] / 100, x[u, j, 5] / 100, ready[u, i], ready[u, j]]
        return z

    # Share the current smoke estimate. Hold posture and flash fixed until the state update.
    base = now[:, :, 3:5]
    actual = now.copy()
    actual[:, :, :3] = updated[:, :, :3]
    angles = updated[:, :, 3:5]
    prior = base + turn.clip(-35, 35)
    opts = dict(
        start=full,
        project=features(projected, prior),
        position=features(actual, prior),
        frozen=features(actual, base),
        observed=features(actual, angles),
        peer=features(actual, base + delta[np.arange(n)[:, None], peer]),
        reverse=features(actual, base - delta),
        state=features(updated, angles, state=True),
    )
    comparisons = [
        ("project", "start"),
        ("position", "project"),
        ("observed", "project"),
        ("observed", "position"),
        ("observed", "frozen"),
        ("observed", "peer"),
        ("observed", "reverse"),
        ("state", "observed"),
        ("state", "project"),
    ]
    return partial(study, opts, comparisons=comparisons)


if __name__ == "__main__":
    main(prepare=prepare, quarter=True, prefix="worldrevupdate16")
