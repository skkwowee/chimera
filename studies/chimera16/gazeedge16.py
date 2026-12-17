"""Forecast five-second damage from turn direction and competing lines of sight."""

import numpy as np
from firstrike16 import I, J, angles, main
from perception16 import builder, channels, peer_index


def attention(h):
    side = np.arange(10) // 5
    v = channels(h, True)["unimpaired"] & (side[:, None] != side)
    past, now = v[:, 0], v[:, 1]
    _, old = angles(h[:, -2])
    _, aim = angles(h[:, -1])
    frozen = h[:, -2].copy()
    frozen[..., 3:5] = h[:, -1, :, 3:5]
    turn = angles(frozen)[1] - old
    active = now * aim
    prior = past * old
    cols = []
    for a, b in ((I, J), (J, I)):
        other = (active.sum(2)[:, a] - active[:, a, b]).clip(0, 1)
        former = (prior.sum(2)[:, a] - prior[:, a, b]).clip(0, 1)
        allies = (active.sum(1)[:, b] - active[:, a, b]).clip(0, 1)
        new = now[:, a, b] & ~past[:, a, b]
        reaction = past[:, a, b] * turn[:, a, b]
        cols.extend(
            [
                turn[:, a, b],
                reaction,
                reaction * now[:, a, b],
                other,
                former,
                other * new,
                former * new,
                allies,
                allies * now[:, a, b],
            ]
        )
    x = np.stack(cols, -1).astype("f")
    assert np.isfinite(x).all()
    idx = peer_index(h[:, -1, :, 5] > 0)
    perm = idx[:, I] * 5 + idx[:, J] % 5
    return x, np.take_along_axis(x, perm[..., None], 1)


def recipes(h):
    valid, models = builder(h)
    base = models["both"]
    del models
    x, control = attention(h)
    return valid, dict(focus=np.dstack([base, x]), peer=np.dstack([base, control]))


if __name__ == "__main__":
    main(recipes, "gazeedge", horizon=320)
