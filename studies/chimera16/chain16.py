"""Encode ordered cross-team damage events and subsequent responses from either side."""

import sys

import numpy as np
from adapter16 import run
from history16 import DEST
from social16 import peer_index


def chains(a):
    ids = np.arange(10)
    mates = ((ids[:, None] // 5 == ids[None, :] // 5) & (ids[:, None] != ids[None, :])).astype(np.float32)
    result = np.zeros((len(a), 5, 10, 14), np.float32)
    # Rows are sources and columns recipients. Never order events in the same bin.
    for t in range(16):
        edge = a[:, t].astype(np.float32)
        prev = a[:, max(0, t - 4) : t].any(1).astype(np.float32)
        reverse = prev.transpose(0, 2, 1)
        other_hit = mates @ reverse
        repeated = edge * prev
        returned = edge * reverse
        assisted = edge * (other_hit > 0)
        focused = edge * ((mates @ prev) > 0)

        def sides(m):
            return [m.sum(2), m.sum(1)]

        count = np.stack([*sides(edge), *sides(repeated), *sides(returned), *sides(assisted), *sides(focused)], 2)
        if t == 0:
            state = np.zeros_like(count)
        state = state * 0.75 + count
        if t >= 11:
            result[:, t - 11] = np.concatenate(
                [state, *[v[..., None] for v in sides(a[:, : t + 1].any(1))], count[:, :, :2]], 2
            )
    return result.clip(0, 5)


def features(h):
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")
    assert links.shape == (len(h), 16, 10, 10)
    z = np.concatenate([chains(part) for part in np.array_split(links, 48)])
    peer = peer_index(h[:, -1, :, 5] > 0)
    swapped = z.copy()
    swapped[..., 2:10] = np.take_along_axis(z[..., 2:10], peer[:, None, :, None], axis=2)
    event = z.copy()
    event[..., 2:10] = 0
    np.testing.assert_allclose(z.reshape(-1, 2, 5, 14).sum(2), swapped.reshape(-1, 2, 5, 14).sum(2), atol=1e-5)
    return dict(person=z, peer=swapped, event=event, empty=z * 0)


def check():
    a = np.zeros((1, 16, 10, 10), np.uint8)
    a[0, 11, 0, 5] = 1
    a[0, 12, 5, 0] = 1
    a[0, 12, 6, 0] = 1
    a[0, 12, 1, 5] = 1
    z = chains(a)
    assert not z[:, 0, :, 2:10].any()
    assert z[0, 1, 5, 4] == z[0, 1, 6, 6] == z[0, 1, 1, 8] == 1
    a[0, 13:] = 1
    np.testing.assert_array_equal(z[:, :2], chains(a)[:, :2])
    print("Verified event direction, strict ordering, assistance, focus and prefix")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    run("--test" in sys.argv, "--maps" in sys.argv, features, "chain")
