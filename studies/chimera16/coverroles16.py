"""Which of four additional sight directions matters, and does helper readiness matter?"""

import numpy as np
from covervalue16 import main
from firstrike16 import I, J, angles
from history16 import OUT


def recipes(h, support):
    yield "direct", None
    yield "support", support
    for j, name in enumerate(("ally_sees_victim", "attacker_sees_other", "ally_sees_attacker", "victim_sees_other")):
        cols = [j // 2 * 4 + j % 2, j // 2 * 4 + j % 2 + 2]
        yield name, support[..., cols]
        yield "drop_" + name, np.delete(support, cols, axis=2)
    yield "previous", support[..., [0, 1, 4, 5]]
    yield "time_mean", (support[..., [0, 1, 4, 5]] + support[..., [2, 3, 6, 7]]) * 0.5
    view = np.load(OUT / "pastview-local.npz")["possible"]
    ready_state = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    actual = []
    shifted = []
    for t in (-2, -1):
        kind, clip, reload = ready_state[:, t].transpose(2, 0, 1)
        ready = (kind >= 4) & (clip > 0) & (reload == 0)
        _, aim = angles(h[:, t])
        for role, (a, b) in enumerate(((I, J), (J, I))):
            peers = a[:, None] // 5 * 5 + (a[:, None] + np.arange(1, 5)) % 5
            live = h[:, t, peers, 5] > 0
            seen = view[:, t, peers, b[:, None]]
            np.testing.assert_array_equal(seen.sum(2), support[..., 4 * role + 2 * (t + 2)])
            pos = np.broadcast_to(np.arange(4), live.shape)
            idx = pos.copy()
            for s in (3, 2, 1):
                idx = np.where(live & np.roll(live, -s, axis=2), (pos + s) % 4, idx)
            np.testing.assert_array_equal(np.sort(idx, axis=2), pos)
            np.testing.assert_array_equal(live, np.take_along_axis(live, idx, 2))
            for z in (ready[:, peers], ready[:, peers] * aim[:, peers, b[:, None]]):
                actual.append((z * seen).sum(2))
                shifted.append((np.take_along_axis(z, idx, 2) * seen).sum(2))
    yield "armed", np.dstack([support, *actual]).astype("f")
    yield "shift", np.dstack([support, *shifted]).astype("f")


if __name__ == "__main__":
    main(recipes, "coverroles")
