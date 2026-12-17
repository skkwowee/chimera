"""Can another teammate's prior sight predict a specific new encounter?"""

import numpy as np
from firstrike16 import I, J, main
from history16 import OUT
from sightmemory16 import recipes


def builder(h):
    valid, models = recipes(h)
    base = models["memory"]
    del models
    possible = np.load(OUT / "pastview-local.npz")["possible"]
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    seen = possible & live[:, None, :, None] & (side[:, None] != side)

    def features(mode):
        cols = []
        for a, b in ((I, J), (J, I)):
            current = seen[:, -1, a, b]
            new = current & ~seen[:, -2, a, b]
            prior = seen[:, -5:-1].sum(2)[:, :, b] - seen[:, -5:-1, a, b].astype(int)
            if mode == "rotated":
                # Rotate opponent identities only within identical current sight states for this viewer.
                source = np.broadcast_to(b, valid.shape).copy()
                for shift in range(4, 0, -1):
                    cand = b // 5 * 5 + (b + shift) % 5
                    ok = live[:, cand] & (seen[:, -1, a, cand] == current) & (seen[:, -2, a, cand] == seen[:, -2, a, b])
                    source = np.where(ok & valid, cand, source)
                order = a * 5 + source % 5 if a is I else source * 5 + a % 5
                np.testing.assert_array_equal(a[order], np.broadcast_to(a, order.shape))
                np.testing.assert_array_equal(b[order], source)
                np.testing.assert_array_equal(np.sort(order, 1), np.broadcast_to(np.arange(50), order.shape))
                prior = np.take_along_axis(prior, order[:, None, :], 2)
            last = prior[:, 0 if mode == "lagged" else -1] > 0
            any_prior = prior.any(1)
            cols.extend([last, any_prior, last & new, any_prior & new, last & ~current])
        return np.dstack([base, *cols]).astype("f")

    return valid, {k: features(k) for k in ("relay", "rotated", "lagged")}


if __name__ == "__main__":
    main(builder, "sightrelay", horizon=320)
