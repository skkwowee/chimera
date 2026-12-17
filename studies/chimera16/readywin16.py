"""Add held-item history and potential sight interactions to the joint round model."""

import sys

import numpy as np
from adapter16 import run
from history16 import OUT
from perception16 import channels, peer_index


def builder(h):
    live = h[:, -5:, :, 5] > 0
    state = np.load(OUT / "readystate-local.npy")
    kind, ammo, reload = state.transpose(3, 0, 1, 2)
    held = (
        np.stack(
            [
                *(kind == i for i in range(5)),
                (ammo == 0) & (kind >= 4),
                ammo.clip(0, 30) / 30,
                (ammo > 0) & (ammo <= 3),
                reload == 1,
                reload < 0,
            ],
            -1,
        ).astype("f")
        * live[..., None]
    )
    seen = channels(h, True)["unimpaired"]
    side = np.arange(10) // 5
    seen = seen & (side[:, None] != side)

    def combine(z):
        active = (z[:, -2:, :, 0:4].sum(-1) == 0) & (z[:, -2:, :, 6] > 0) & (z[:, -2:, :, 8] == 0) & live[:, -2:]
        exposure = seen.swapaxes(2, 3)
        extra = np.zeros((*live.shape, 4), dtype="f")
        extra[:, -2:] = np.stack(
            [seen.any(3), exposure.any(3), seen.any(3) & active, (exposure & active[:, :, None, :]).any(3)], -1
        )
        return np.concatenate([z, extra], -1)

    perm = peer_index(live[:, -1])
    swapped = np.take_along_axis(held, perm[:, None, :, None], axis=2)
    np.testing.assert_allclose(held.reshape(-1, 2, 5, 10).sum(2), swapped.reshape(-1, 2, 5, 10).sum(2), atol=1e-6)
    person = combine(held)
    event = person.copy()
    event[..., 10:] = 0
    assert not person[~live].any()
    return dict(person=person, event=event, peer=combine(swapped), empty=np.zeros_like(person))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "readywin")
