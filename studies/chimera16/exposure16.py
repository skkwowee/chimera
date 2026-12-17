"""Test personal exposure, reciprocity, and the time since an opponent last spotted a player."""

import sys

import numpy as np
from adapter16 import run
from history16 import DEST, OUT
from social16 import peer_index


def builder(h):
    s = np.load(OUT / "spots-local.npy", mmap_mode="r")
    flag = np.load(DEST / "observed_local.npy", mmap_mode="r")[..., 0] > 0
    live = h[..., 5] > 0
    seen = s.any(2)
    reverse = s.any(3)
    mutual = (s & s.swapaxes(2, 3)).any(2)
    assert not (seen & ~flag).any()
    steps = []
    for t in range(12, 17):
        a = seen[:, t]
        b = flag[:, t]
        lost = ~a & seen[:, t - 1]
        old = ~a & ~lost & seen[:, t - 4 : t - 1].any(1)
        z = np.stack(
            [
                a,
                b,
                reverse[:, t],
                mutual[:, t],
                a & ~mutual[:, t],
                b & ~a,
                s[:, t].sum(1) > 1,
                a & seen[:, t - 1],
                a & ~seen[:, t - 1],
                lost,
                old,
                lost & mutual[:, t - 1],
                seen[:, t - 4 : t].mean(1),
                reverse[:, t - 4 : t].mean(1),
            ],
            -1,
        )
        steps.append(z * live[:, t, :, None])
    person = np.stack(steps, 1).astype(np.float32)
    idx = peer_index(live[:, -5:].reshape(-1, 10)).reshape(person.shape[:3])
    peer = np.take_along_axis(person, idx[..., None], 2)
    np.testing.assert_array_equal(person.reshape(-1, 2, 5, 14).sum(2), peer.reshape(-1, 2, 5, 14).sum(2))
    event = person.copy()
    event[..., 7:] = 0
    return dict(person=person, peer=peer, event=event, empty=np.zeros_like(person))


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, builder, "exposure")
