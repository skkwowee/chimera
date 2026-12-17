"""Does the identity of a previously visible opponent improve first damage forecasts?"""

import numpy as np
from firehit16 import builder
from firstrike16 import I, J, main
from history16 import OUT
from perception16 import peer_index


def recipes(h):
    valid, models = builder(h, True)
    base = models["joint"]
    del models
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    perm = peer_index(h[:, -1, :, 5] > 0)

    def features(seq):
        cols = []
        for a, b in ((I, J), (J, I)):
            old = seq[:, :, a, b]
            recent = old[:, -3:].any(1)
            covered = (~seen[:, -1, a, b]) & (~seen[:, -2, a, b])
            cols.extend([old.mean(1), recent, old[:, :4].any(1), recent & covered, recent & seen[:, -1, a, b]])
        return np.dstack([base, *cols]).astype("f")

    history = seen[:, :-2]
    alt = np.take_along_axis(history, perm[:, None, None, :], axis=3)
    np.testing.assert_array_equal(history.sum(3), alt.sum(3))
    return valid, dict(memory=features(history), peer=features(alt), reversed=features(history[:, ::-1]))


if __name__ == "__main__":
    main(recipes, "sightmemory", horizon=320)
