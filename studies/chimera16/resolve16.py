"""Who remains active after linked damage, and who followed up on a teammate's exchange?"""

import sys

import numpy as np
from adapter16 import run
from history16 import DEST
from social16 import peer_index


def resolve(a, live):
    ids = np.arange(10)
    mates = ((ids[:, None] // 5 == ids[None, :] // 5) & (ids[:, None] != ids[None, :])).astype(np.float32)
    out = np.zeros((len(a), 5, 10, 14), np.float32)
    for t in range(11, 16):
        links = a[:, t - 5 : t + 1].any(1)
        active = live[:, t + 1]
        incoming = links.transpose(0, 2, 1)
        # For a player i and counterpart j, distinguish a teammate's earlier and later involvement.
        later = np.zeros_like(links)
        earlier = np.zeros_like(links)
        for k in range(t - 5, t):
            first = a[:, k]
            rest = a[:, k + 1 : t + 1].any(1)
            later |= first.transpose(0, 2, 1).astype(bool) & ((mates @ rest.astype(np.float32)) > 0)
            earlier |= rest & ((mates @ first.transpose(0, 2, 1).astype(np.float32)) > 0)
        for k, edges in enumerate([links, incoming, links & incoming, later, earlier]):
            out[:, t - 11, :, 2 * k] = (edges & active[:, None]).sum(2)
            out[:, t - 11, :, 2 * k + 1] = (edges & ~active[:, None]).sum(2)
        out[:, t - 11, :, 10:] = np.stack([links.sum(2), incoming.sum(2), a[:, t].sum(2), a[:, t].sum(1)], 2)
    return out


def features(h):
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")
    assert links.shape == (len(h), 16, 10, 10)
    z = np.concatenate([resolve(links[ix], h[ix, :, :, 5] > 0) for ix in np.array_split(np.arange(len(h)), 48)])
    order = peer_index(h[:, -1, :, 5] > 0)
    peer = z.copy()
    peer[..., :10] = np.take_along_axis(z[..., :10], order[:, None, :, None], axis=2)
    event = z.copy()
    event[..., 4:10] = 0
    np.testing.assert_array_equal(peer.reshape(-1, 2, 5, 14).sum(2), z.reshape(-1, 2, 5, 14).sum(2))
    return dict(person=z, peer=peer, event=event, empty=z * 0)


def check():
    a = np.zeros((1, 16, 10, 10), np.uint8)
    live = np.ones((1, 17, 10), bool)
    a[0, 11, 5, 0] = 1
    a[0, 12, 1, 5] = 1
    a[0, 12, 5, 2] = 1
    live[0, 13:, 5] = False
    z = resolve(a, live)
    assert z[0, 0, 0, 2] == z[0, 1, 0, 3] == z[0, 1, 0, 7] == z[0, 1, 1, 9] == 1
    assert not z[0, 1, 2, 6:8].any()
    a[:, 13:] = 0
    live[:, 14:] = False
    np.testing.assert_array_equal(z[:, :2], resolve(a, live)[:, :2])
    print("Verified partner status, ordered follow-up, same-bin exclusion and prefix")


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
    run("--test" in sys.argv, "--maps" in sys.argv, features, "resolve")
