"""Reconstruct each recent event channel independently for both teams."""

import numpy as np
from edge16 import prior_hits
from history16 import DEST, development


def main():
    d, h, _, _ = development()
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")[: len(d)]
    got = prior_hits(len(d))
    for a in range(10):
        allies = [i for i in range(10) if i // 5 == a // 5 and i != a]
        for b in range(10):
            if a // 5 == b // 5:
                continue
            direct = links[:, :, a, b]
            back = links[:, :, b, a]
            ally_in = links[:, :, b, allies].any(-1)
            ally_out = links[:, :, allies, b].any(-1)
            for k, sl in enumerate([slice(-1, None), slice(-4, -1), slice(-10, -4)]):
                for j, stream in enumerate([direct, back, ally_in, ally_out]):
                    np.testing.assert_array_equal(got[:, a, b, k * 4 + j], stream[:, sl].any(1))
    assert len(h) == len(got)
    print("Verified 12 directed event channels for each of 50 opposing pairs", len(d))


if __name__ == "__main__":
    main()
