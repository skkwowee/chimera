"""Predict movement of the opposing side relative to each player's current location."""

import sys

import numpy as np
from nextmark15 import run

# The nextmark trainer selects target column one for names beginning with five.
MODES = ("inward", "inwardpeer", "fiveout", "fiveoutpeer")


def targets(h, idx):
    i = np.flatnonzero(idx >= 0)
    j = idx[i]
    np.testing.assert_array_equal(h[i, -1], h[j, 6])
    start = h[i, -1]
    end = h[j, -1]
    center = start[:, :, None, :3]
    before = np.linalg.norm(center - start[:, None, :, :3], axis=-1)
    after = np.linalg.norm(center - end[:, None, :, :3], axis=-1)
    side = np.arange(10) // 5
    rival = (side[:, None] != side[None, :]) & (start[:, None, :, 5] > 0) & (end[:, None, :, 5] > 0)
    incoming = (rival & (before - after >= 400) & (after <= 750)).any(-1)
    outgoing = (rival & (after - before >= 400) & (before <= 750)).any(-1)
    out = np.full((len(h), 10, 2), -1, dtype=np.int64)
    out[i] = np.where(start[:, :, 5, None] > 0, np.stack([incoming, outgoing], -1), -1)
    return out


def check():
    from features14 import development
    from transitions15 import targets as link

    d, h, r, _ = development()
    _, idx = link(d, h, r)
    lab = targets(h, idx)
    order = [2, 1, 4, 3, 0, 8, 7, 6, 5, 9]
    np.testing.assert_array_equal(targets(h[:, :, order], idx), lab[:, order])
    for i in np.flatnonzero(idx >= 0)[::37]:
        for k in range(10):
            a = h[i, -1, k]
            if a[5] <= 0:
                continue
            pair = [False, False]
            for other in range(10):
                if other // 5 == k // 5:
                    continue
                b = h[i, -1, other]
                c = h[idx[i], -1, other]
                if min(b[5], c[5]) <= 0:
                    continue
                x = np.linalg.norm(a[:3] - b[:3])
                y = np.linalg.norm(a[:3] - c[:3])
                pair[0] |= x - y >= 400 and y <= 750
                pair[1] |= y - x >= 400 and x <= 750
            np.testing.assert_array_equal(lab[i, k], pair)
    print("Direction and player order verified", flush=True)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    prefix = "rivalflowmaps" if transfer else "rivalflow"
    if "--test" in sys.argv:
        check()
    elif "--score" in sys.argv:
        from checksuccession15 import main

        main(prefix, target_fn=targets, modes=MODES, expected=None)
    else:
        run(prefix, MODES, targets, transfer)
